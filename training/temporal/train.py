"""Distributed FSDP training for the temporal-split PhenoGemini-LLM model."""
import argparse
import importlib
import math
import os
import pickle
import pkgutil
import sys

import numpy as np

if np.__version__.startswith("1."):
    import numpy.core

    sys.modules["numpy._core"] = numpy.core
    for _, _mod_name, _ in pkgutil.iter_modules(numpy.core.__path__):
        if _mod_name.startswith("test") or _mod_name.endswith("_tests"):
            continue
        try:
            sys.modules[f"numpy._core.{_mod_name}"] = importlib.import_module(f"numpy.core.{_mod_name}")
        except Exception:
            pass

import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import FullyShardedDataParallelPlugin, set_seed
from peft import LoraConfig, TaskType, get_peft_model
from torch.distributed.fsdp import CPUOffload
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from transformers.models.qwen3_moe import Qwen3MoeForCausalLM

DATASET_PKL = os.environ["PHG_TRAIN_PKL"]

NUM_TOKENS_OLD = 151669
NUM_EXPERTS_OLD = 128


def wrap_prompt(prompt: str, tokenizer) -> str:
    break_statement_1 = "\nWe can find some patients with similar phenotypes, such as:"
    break_statement_2 = "\nBased on all the information above, and my own general knowledge, this patient is likely to have a mutation in"
    prompt_part_1, prompt_part_2 = prompt.split(break_statement_1)
    prompt_part_2, prompt_part_3 = prompt_part_2.split(break_statement_2)
    prompt_part_2 = break_statement_1 + prompt_part_2
    prompt_part_3 = break_statement_2 + prompt_part_3
    messages = [
        {
            "role": "user",
            "content": prompt_part_1 + " We want to find the pathogenic gene mutation.",
        }
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return text + prompt_part_2[1:] + "\n</think>" + prompt_part_3 + " "


class GeneDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        prompt = wrap_prompt(sample["prompt"], self.tokenizer)
        input_ids = self.tokenizer(prompt)["input_ids"]
        output_id = self.tokenizer(sample["query_patient_gene_token"])["input_ids"][0]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "output_id": torch.tensor(output_id, dtype=torch.long),
        }


class DataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        input_ids_list = [item["input_ids"] for item in batch]
        attention_mask_list = [torch.ones_like(item["input_ids"]) for item in batch]
        output_ids_list = [item["output_id"] for item in batch]
        seq_lengths = [len(ids) for ids in input_ids_list]
        padded_input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids_list, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        padded_attention_mask = torch.nn.utils.rnn.pad_sequence(
            attention_mask_list, batch_first=True, padding_value=0
        )
        output_ids_tensor = torch.stack(output_ids_list)
        return {
            "input_ids": padded_input_ids,
            "attention_mask": padded_attention_mask.bool(),
            "output_ids": output_ids_tensor,
            "seq_len": torch.tensor(seq_lengths, dtype=torch.long),
        }


def freeze_partial_weights(module, num_frozen_rows: int) -> None:
    def hook(grad):
        grad[:num_frozen_rows] = 0
        return grad

    module.weight.register_hook(hook)


def training_loop(
    max_steps: int = -1,
    num_epoch: int = 1,
    grad_accum_steps: int = 2,
    cpu_offload: bool = False,
) -> None:
    os.environ["FSDP_OFFLOAD_PARAMS"] = "true" if cpu_offload else "false"

    fsdp_plugin = FullyShardedDataParallelPlugin(
        fsdp_version=1,
        auto_wrap_policy="transformer_based_wrap",
        transformer_cls_names_to_wrap=["Qwen3MoeDecoderLayer"],
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        activation_checkpointing=False,
    )

    set_seed(0)
    accelerator = Accelerator(
        fsdp_plugin=fsdp_plugin,
        gradient_accumulation_steps=1,
        cpu=False,
    )

    with open(DATASET_PKL, "rb") as f:
        samples = pickle.load(f)

    tokenizer = AutoTokenizer.from_pretrained("qwen3-moe-30b-tokenizer-8-gene-expert")
    model = Qwen3MoeForCausalLM.from_pretrained(
        "qwen3-moe-30b-model-8-gene-expert", dtype=torch.bfloat16
    )
    model.config.use_cache = False

    freeze_partial_weights(model.get_input_embeddings(), NUM_TOKENS_OLD)
    freeze_partial_weights(model.get_output_embeddings(), NUM_TOKENS_OLD)
    for layer in model.model.layers:
        freeze_partial_weights(layer.mlp.gate, NUM_EXPERTS_OLD)

    all_params = model.state_dict()
    trainable_params = {
        k: all_params[k]
        for k in all_params
        if "embed_tokens" in k or "lm_head" in k or "mlp.gate.weight" in k
    }
    trainable_params.update(
        {
            k: all_params[k]
            for k in all_params
            if "mlp.experts" in k
            and int(k.split(".mlp.experts.")[1].split(".")[0]) >= NUM_EXPERTS_OLD
        }
    )

    lora_config = LoraConfig(
        r=16,
        target_modules=["q_proj", "v_proj", "o_proj", "k_proj"],
        modules_to_save=None,
        task_type=TaskType.CAUSAL_LM,
        lora_alpha=32,
        lora_dropout=0.05,
    )
    lora_model = get_peft_model(model, lora_config).to(torch.bfloat16)
    for k in trainable_params:
        lora_model.model.get_parameter(k).requires_grad_(True)

    save_steps = 2500
    batch_size = 1
    init_lr = 1e-4

    opt = torch.optim.AdamW([p for p in lora_model.parameters() if p.requires_grad], lr=init_lr)
    loss_func = nn.CrossEntropyLoss()

    gene_dataset = GeneDataset(data=samples, tokenizer=tokenizer)
    data_collator = DataCollator(tokenizer=tokenizer)
    data_loader = DataLoader(
        gene_dataset, batch_size=batch_size, shuffle=True, collate_fn=data_collator
    )

    fsdp_model, fsdp_opt, fsdp_data_loader = accelerator.prepare(lora_model, opt, data_loader)

    num_micro_batches = len(fsdp_data_loader)
    num_update_steps_per_epoch = math.ceil(num_micro_batches / grad_accum_steps)

    if accelerator.is_main_process:
        n_train = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
        eff_bs = accelerator.num_processes * batch_size * grad_accum_steps
        print(
            f"World size: {accelerator.num_processes} | Grad Accum: {grad_accum_steps} | "
            f"Effective Global Batch: {eff_bs} | CPU Offload: {cpu_offload}"
        )
        print(
            f"Micro-batches/epoch: {num_micro_batches} | "
            f"Optimizer update steps/epoch: {num_update_steps_per_epoch} | "
            f"Trainable params: {n_train:,}"
        )

    for epoch in range(num_epoch):
        fsdp_model.train()
        total_loss_gene = 0.0
        update_step = 0

        data_iterator = (
            tqdm(fsdp_data_loader, desc=f"Epoch {epoch + 1}/{num_epoch}")
            if accelerator.is_main_process
            else fsdp_data_loader
        )

        fsdp_opt.zero_grad(set_to_none=True)

        for micro_step, batch in enumerate(data_iterator):
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            output_ids = batch["output_ids"]

            is_last_micro = (micro_step + 1) == num_micro_batches
            is_step_boundary = ((micro_step + 1) % grad_accum_steps == 0) or is_last_micro
            if is_last_micro and (num_micro_batches % grad_accum_steps != 0):
                current_accum_divisor = num_micro_batches % grad_accum_steps
            else:
                current_accum_divisor = grad_accum_steps

            model_outputs = fsdp_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                logits_to_keep=1,
            )
            logits_of_interest = model_outputs.logits[:, -1, :].clone()
            logits_of_interest[:, :NUM_TOKENS_OLD] = -torch.inf
            del model_outputs

            loss_gene = loss_func(logits_of_interest, output_ids)
            del logits_of_interest

            loss = loss_gene / current_accum_divisor
            loss_gene_detached = loss_gene.detach()
            del loss_gene

            accelerator.backward(loss)
            del loss

            gathered_losses = accelerator.gather(loss_gene_detached)
            mean_loss = torch.mean(gathered_losses).item()
            total_loss_gene += mean_loss
            running_avg_loss = total_loss_gene / (micro_step + 1)
            del loss_gene_detached, gathered_losses

            if is_step_boundary:
                fsdp_opt.step()
                fsdp_opt.zero_grad(set_to_none=True)
                update_step += 1

                if accelerator.is_main_process:
                    data_iterator.set_postfix(
                        opt_step=f"{update_step}/{num_update_steps_per_epoch}",
                        avg_loss=f"{running_avg_loss:.4f}",
                    )

                if max_steps > 0 and update_step == max_steps:
                    accelerator.wait_for_everyone()
                    out_dir = f"checkpoints/phenogemini_temporal_smoke_s{update_step}"
                    accelerator.save_model(fsdp_model, out_dir)
                    if accelerator.is_main_process:
                        print(f"Saved checkpoint to {out_dir}")
                    return

                if update_step % save_steps == 0 or update_step == num_update_steps_per_epoch:
                    accelerator.wait_for_everyone()
                    accelerator.save_model(
                        fsdp_model,
                        f"checkpoints/phenogemini_temporal_e{epoch + 1}_s{update_step}",
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--num_epoch", type=int, default=1)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--cpu_offload", action="store_true")
    args = parser.parse_args()
    training_loop(
        max_steps=args.max_steps,
        num_epoch=args.num_epoch,
        grad_accum_steps=args.grad_accum_steps,
        cpu_offload=args.cpu_offload,
    )
