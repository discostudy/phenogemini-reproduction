"""Initialize Qwen3-30B-A3B with expanded gene vocabulary and 8 added experts per MoE layer."""
import importlib
import json
import os
import pickle
import pkgutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict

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


def load_sharded_safetensors(checkpoint_folder: str) -> Dict[str, Any]:
    folder_path = Path(checkpoint_folder)
    index_files = list(folder_path.glob("*.index.json"))
    if not index_files:
        raise FileNotFoundError(f"Could not find a .index.json file in {checkpoint_folder}")

    index_path = index_files[0]
    with open(index_path, "r", encoding="utf-8") as f:
        index_data = json.load(f)

    weight_map = index_data.get("weight_map")
    if not weight_map:
        raise ValueError(f"Index file {index_path} does not contain a 'weight_map'.")

    shards = defaultdict(list)
    for tensor_name, shard_filename in weight_map.items():
        shards[shard_filename].append(tensor_name)

    state_dict = {}
    for shard_filename, tensor_names in tqdm(shards.items(), desc="Loading base shards"):
        shard_path = folder_path / shard_filename
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for tensor_name in tensor_names:
                state_dict[tensor_name] = f.get_tensor(tensor_name)
    return state_dict


def main() -> None:
    torch.manual_seed(0)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    num_tokens_old = len(tokenizer)

    with open(DATASET_PKL, "rb") as f:
        samples = pickle.load(f)

    gene_tokens = sorted(list({i["query_patient_gene_token"] for i in samples}))
    tokenizer.add_tokens(gene_tokens, special_tokens=False)
    num_tokens_new = len(tokenizer)
    print(f"Base vocab: {num_tokens_old} | Added gene tokens: {len(gene_tokens)} | Expanded vocab: {num_tokens_new}")

    tok_dir = "qwen3-moe-30b-tokenizer-8-gene-expert"
    tokenizer.save_pretrained(tok_dir)

    config = PretrainedConfig.from_json_file(os.path.join(MODEL_DIR, "config.json"))
    config.num_experts += 8
    config.vocab_size = num_tokens_new

    model = Qwen3MoeForCausalLM(config)
    state_dict_old = load_sharded_safetensors(MODEL_DIR)
    state_dict_current = model.state_dict()

    with torch.no_grad():
        for key, value_source in state_dict_old.items():
            value_target = state_dict_current[key]
            if value_source.shape == value_target.shape:
                value_target.copy_(value_source)
            else:
                mu = value_source.float().mean(axis=0)
                sigma = value_source.float().std(axis=0)
                value_target[: value_source.shape[0]].copy_(value_source)
                sampled = torch.distributions.Normal(mu, sigma).sample(
                    [value_target.shape[0] - value_source.shape[0]]
                )
                value_target[value_source.shape[0] :].copy_(sampled.to(value_target.dtype))

    model = model.to(torch.bfloat16)
    mdl_dir = "qwen3-moe-30b-model-8-gene-expert"
    model.save_pretrained(mdl_dir)
    print(f"Saved initialized tokenizer to ./{tok_dir} and model to ./{mdl_dir}")


if __name__ == "__main__":
    main()
