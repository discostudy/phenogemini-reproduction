#!/usr/bin/env python3
"""Fine-tune PubMedBERT as a query-document cross-encoder reranker."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.nn import CrossEntropyLoss
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)



@dataclass
class PairDataset(Dataset):
    queries: List[str]
    docs: List[str]
    labels: List[int]
    tokenizer: AutoTokenizer
    max_length: int = 384

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        enc = self.tokenizer(
            self.queries[idx],
            self.docs[idx],
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class WeightedTrainer(Trainer):
    def __init__(self, *args, pos_weight: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_fn = CrossEntropyLoss(weight=torch.tensor([1.0, pos_weight]))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop('labels')
        outputs = model(**inputs)
        logits = outputs.logits
        if logits.device != self.loss_fn.weight.device:
            self.loss_fn = self.loss_fn.to(logits.device)
        loss = self.loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Fine-tune PubMedBERT reranker')
    ap.add_argument('--model-name', default='microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext')
    ap.add_argument('--dev-tsv', type=Path, required=True)
    ap.add_argument('--test-tsv', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--max-length', type=int, default=384)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--eval-ratio', type=float, default=0.15)
    ap.add_argument('--pos-weight', type=float, default=3.0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    def read_pairs(path):
        df = pd.read_csv(path, sep='\t')
        cols = ['omim_id','pmid','query','doc','label']
        df = df[cols].dropna().reset_index(drop=True)
        if not df.label.isin([0,1]).all():
            raise ValueError("Expected binary labels")
        return df
    dev_df = read_pairs(args.dev_tsv)
    test_df = read_pairs(args.test_tsv)
    if args.out_dir.exists():
        raise FileExistsError(args.out_dir)

    train_df, val_df = train_test_split(
        dev_df,
        test_size=args.eval_ratio,
        stratify=dev_df['label'],
        random_state=args.seed
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    train_ds = PairDataset(train_df['query'].tolist(), train_df['doc'].tolist(), train_df['label'].tolist(), tokenizer, args.max_length)
    val_ds = PairDataset(val_df['query'].tolist(), val_df['doc'].tolist(), val_df['label'].tolist(), tokenizer, args.max_length)

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)

    training_args = TrainingArguments(
        output_dir=str(args.out_dir / 'trainer_cache'),
        overwrite_output_dir=True,
        do_train=True,
        do_eval=True,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss',
        greater_is_better=False,
        seed=args.seed,
        fp16=True,
        logging_strategy='steps',
        logging_steps=50,
        save_total_limit=1,
        report_to=['none'],
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        pos_weight=args.pos_weight,
    )

    trainer.train()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.out_dir / 'model'))
    tokenizer.save_pretrained(str(args.out_dir / 'tokenizer'))

    def predict(df: pd.DataFrame) -> Dict[str, np.ndarray]:
        ds = PairDataset(df['query'].tolist(), df['doc'].tolist(), df['label'].tolist(), tokenizer, args.max_length)
        preds = trainer.predict(ds)
        probs = torch.softmax(torch.tensor(preds.predictions), dim=1)[:, 1].numpy()
        return {'loss': float(preds.metrics['test_loss']), 'probs': probs}

    dev_pred = predict(dev_df)
    test_pred = predict(test_df)

    dev_df_out = dev_df.copy()
    dev_df_out['prob'] = dev_pred['probs']
    test_df_out = test_df.copy()
    test_df_out['prob'] = test_pred['probs']

    dev_df_out.to_csv(args.out_dir / 'scores_dev.tsv', sep='\t', index=False)
    test_df_out.to_csv(args.out_dir / 'scores_test.tsv', sep='\t', index=False)

    summary = {
        'model_name': args.model_name,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'max_length': args.max_length,
        'seed': args.seed,
        'eval_ratio': args.eval_ratio,
        'pos_weight': args.pos_weight,
        'train_size': len(train_df),
        'val_size': len(val_df),
        'dev_loss': dev_pred['loss'],
        'test_loss': test_pred['loss'],
    }
    with (args.out_dir / 'summary.json').open('w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()
