"""Initialize temporal-split Qwen3-30B-A3B with expanded gene vocabulary and 8 added experts per MoE layer."""
import importlib
import json
import os
import pickle
import pkgutil
import sys
from collections import defaultdict
from pathlib import Path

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
from safetensors.torch import safe_open
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from transformers.configuration_utils import PretrainedConfig
from transformers.models.qwen3_moe import Qwen3MoeForCausalLM

MODEL_DIR = os.environ["PHG_BASE"]
DATASET_PKL = os.environ["PHG_TRAIN_PKL"]
TOK_DIR_OVERRIDE = os.environ.get("PHG_TOKENIZER")

OUT_TOK_DIR = "qwen3-moe-30b-tokenizer-8-gene-expert"
OUT_MDL_DIR = "qwen3-moe-30b-model-8-gene-expert"
NEW_EXPERTS_PER_LAYER = 8


def load_sharded_safetensors(checkpoint_folder: str) -> dict:
    folder_path = Path(checkpoint_folder)
    index_path = list(folder_path.glob("*.index.json"))[0]
    with open(index_path, "r", encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]
    shards = defaultdict(list)
    for tensor_name, shard_filename in weight_map.items():
        shards[shard_filename].append(tensor_name)
    state_dict = {}
    for shard_filename, tensor_names in tqdm(shards.items(), desc="Loading base shards"):
        with safe_open(folder_path / shard_filename, framework="pt", device="cpu") as f:
            for tensor_name in tensor_names:
                state_dict[tensor_name] = f.get_tensor(tensor_name)
    return state_dict


def main() -> None:
    with open(DATASET_PKL, "rb") as f:
        samples = pickle.load(f)
    needed_genes = sorted(list({i["query_patient_gene_token"] for i in samples}))

    if TOK_DIR_OVERRIDE:
        tokenizer = AutoTokenizer.from_pretrained(TOK_DIR_OVERRIDE)
        vocab = tokenizer.get_vocab()
        missing = [g for g in needed_genes if g not in vocab]
        if missing:
            raise ValueError(f"Missing {len(missing)} gene tokens in PHG_TOKENIZER")
    else:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        tokenizer.add_tokens(needed_genes, special_tokens=False)

    tokenizer.save_pretrained(OUT_TOK_DIR)
    print(f"Samples: {len(samples):,} | Gene tokens: {len(needed_genes):,} | Vocab size: {len(tokenizer):,}")

    config = PretrainedConfig.from_json_file(f"{MODEL_DIR}/config.json")
    config.num_experts += NEW_EXPERTS_PER_LAYER
    config.vocab_size = len(tokenizer)

    torch.set_default_dtype(torch.bfloat16)
    model = Qwen3MoeForCausalLM(config)
    torch.set_default_dtype(torch.float32)

    state_dict_old = load_sharded_safetensors(MODEL_DIR)
    state_dict_current = model.state_dict()

    torch.manual_seed(42)
    with torch.no_grad():
        for key, value_source in tqdm(state_dict_old.items(), desc="Copying base weights"):
            value_target = state_dict_current[key]
            src_bf16 = value_source.to(torch.bfloat16)
            if src_bf16.shape == value_target.shape:
                value_target.copy_(src_bf16)
            else:
                n_old = src_bf16.shape[0]
                n_add = value_target.shape[0] - n_old
                value_target[:n_old].copy_(src_bf16)
                mu = src_bf16.float().mean(dim=0)
                sigma = src_bf16.float().std(dim=0).clamp_min(1e-6)
                init_new = torch.distributions.Normal(mu, sigma).sample([n_add]).to(torch.bfloat16)
                value_target[n_old:].copy_(init_new)

    model.save_pretrained(OUT_MDL_DIR)
    print(f"Saved initialized tokenizer to ./{OUT_TOK_DIR} and model to ./{OUT_MDL_DIR}")


if __name__ == "__main__":
    main()
