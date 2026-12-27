"""Score query-document pairs with a fine-tuned PubMedBERT cross-encoder."""
import argparse
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=16)
    a = p.parse_args()

    import pandas as pd
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if a.output.exists():
        raise FileExistsError(a.output)
    d = pd.read_csv(a.pairs, sep="\t")
    if not {"query_text", "document_text"} <= set(d.columns):
        raise ValueError("Expected columns: query_text, document_text")

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model).to(a.device).eval()
    scores = []
    for i in range(0, len(d), a.batch_size):
        b = d.iloc[i : i + a.batch_size]
        x = tok(
            b.query_text.fillna("").tolist(),
            b.document_text.fillna("").tolist(),
            padding="max_length",
            truncation=True,
            max_length=384,
            return_tensors="pt",
        ).to(a.device)
        with torch.inference_mode():
            scores.extend(model(**x).logits.softmax(-1)[:, 1].cpu().tolist())

    out = d[[c for c in ["omim_id", "pmid"] if c in d.columns]].copy()
    out["rerank_prob"] = scores
    a.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.output, sep="\t", index=False)


if __name__ == "__main__":
    main()
