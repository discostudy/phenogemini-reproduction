"""Build token-budgeted Twin-Patient training prompts from cleaned records and retrieved neighbors."""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np

LEAD = "We can find some patients with similar phenotypes, such as:"
END = "Based on all the information above, and my own general knowledge, this patient is likely to have a mutation in"


def read_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if len({str(r["patient_uid"]) for r in rows}) != len(rows):
        raise ValueError("Non-unique patient_uid")
    for r in rows:
        if not r.get("pmid") or not str(r["entrez_gene_id"]).isdigit():
            raise ValueError("Expected PMID and numeric Entrez Gene ID")
        phrases = r["phenotypes_cleaned"]
        if not isinstance(phrases, list) or not phrases or not all(isinstance(p, str) and p.strip() for p in phrases):
            raise ValueError("Expected a non-empty list of cleaned phenotype strings")
        token = "<|PhenoGemini-Special-Token-Entrez-ID-" + str(r["entrez_gene_id"]) + "|>"
        if r.setdefault("gene_token", token) != token:
            raise ValueError("Token and Entrez Gene ID disagree")
    return rows


def compose(desc: str, entries: list[str]) -> str:
    return "\n".join([f"For a patient who presents with {desc}.", LEAD, *entries, END])


def generate(rows: list[dict], neighbors: np.ndarray, order: np.ndarray, tokenizer, cap: int = 2560):
    desc = [", ".join(p.strip() for p in row["phenotypes_cleaned"]) for row in rows]
    entries = [
        f"A patient presents with {text}. This patient has a mutation in {r['gene_token']}."
        for text, r in zip(desc, rows)
    ]
    eligible = np.zeros(len(rows), dtype=bool)
    eligible[order] = True
    if eligible.sum() != len(order) or order.min() < 0 or order.max() >= len(rows):
        raise ValueError("Invalid query order")
    if neighbors.shape[0] != len(rows) or neighbors.min() < 0 or neighbors.max() >= len(rows):
        raise ValueError("Invalid neighbor matrix")
    pmids = np.asarray([int(r["pmid"]) for r in rows])

    for i in order:
        near = neighbors[i]
        near = near[eligible[near]]
        if np.any(pmids[near] == pmids[i]) or len(set(near.tolist())) != len(near):
            raise ValueError("Duplicate or same-PMID reference")
        if len(near) < 1:
            raise ValueError(f"No eligible neighbor for record index {i}")
        context = [entries[j] for j in near]
        prompt = compose(desc[i], context)
        while len(tokenizer.encode(prompt, add_special_tokens=False)) > cap:
            context.pop()
            if not context:
                raise ValueError("No complete neighbor entry fits the token budget")
            prompt = compose(desc[i], context)
        yield {
            "patient_uid": str(rows[i]["patient_uid"]),
            "prompt": prompt,
            "query_patient_gene_token": rows[i]["gene_token"],
            "similar_patients_count": len(context),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True, help="JSONL records file")
    parser.add_argument("--neighbors", type=Path, required=True, help="NumPy neighbor index matrix (.npy)")
    parser.add_argument("--tokenizer", required=True, help="Tokenizer path or model identifier")
    parser.add_argument("--split", choices=["full", "temporal"], default="full")
    parser.add_argument("--token-cap", type=int, default=2560)
    parser.add_argument("--output", type=Path, required=True, help="Output training pickle (.pkl)")
    a = parser.parse_args()

    if a.output.exists():
        raise FileExistsError(a.output)

    from transformers import AutoTokenizer

    rows = read_records(a.records)
    neighbors = np.load(a.neighbors, mmap_mode="r")
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer)

    if a.split == "full":
        order = np.arange(len(rows), dtype=np.int64)
    else:
        order = np.array([i for i, r in enumerate(rows) if r.get("train_temporal") is True], dtype=np.int64)
        if len(order) == 0:
            raise ValueError("No records marked with train_temporal=true")

    samples = list(generate(rows, neighbors, order, tokenizer=tokenizer, cap=a.token_cap))
    vocab = {s["query_patient_gene_token"] for s in samples}

    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("xb") as fp:
        pickle.dump(samples, fp, protocol=4)

    print(json.dumps({"n": len(samples), "vocab": len(vocab), "output": str(a.output)}))


if __name__ == "__main__":
    main()
