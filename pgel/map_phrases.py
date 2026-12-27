"""Map newline-delimited English phenotype phrases to ranked HPO candidates (JSONL)."""
import argparse
import json
import sys
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from pgel.config import PipelineConfig
from pgel.hpo_loader import load_hpo_terms
from pgel.phenotype_cleaner import PhenotypeCleaner
from pgel.reranker import build_reranker
from pgel.run_postprocess import build_generator, build_ranker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hpo", type=Path, required=True)
    parser.add_argument("--embedding-cache", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "configs" / "hpo_mapping.yaml")
    parser.add_argument("--device", default="cpu")
    a = parser.parse_args()

    if a.output.exists():
        raise FileExistsError(a.output)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    cfg["hpo_resource"].update(path=str(a.hpo), cache_embeddings=str(a.embedding_cache))
    cfg["embedding_model"].update(device=a.device, similarity_device=a.device)
    cfg["reranker"]["device"] = a.device

    config = PipelineConfig(cfg)
    generator = build_generator(config, load_hpo_terms(a.hpo, "json"))
    ranker = build_ranker(config)
    verifier = build_reranker(config.reranker_cfg)
    cleaner = PhenotypeCleaner()

    a.output.parent.mkdir(exist_ok=True, parents=True)
    with a.input.open(encoding="utf-8") as src, a.output.open("x", encoding="utf-8") as dest:
        for i, line in enumerate(src, 1):
            text = cleaner.clean_text(line)
            if not text:
                continue
            candidates = verifier.score(text, generator.generate(text))
            result = ranker.rank(candidates)
            dest.write(json.dumps(dict(line=i, phrase=text, **result), ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
