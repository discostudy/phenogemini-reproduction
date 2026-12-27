"""Retrieve same-PMID-masked top-k Twin-Patient neighbors using S-PubMedBert-MS-MARCO."""
import argparse
from pathlib import Path
import numpy as np

try:
    from training.prepare import read_records
except ImportError:
    from prepare import read_records


def retrieve(rows: list[dict], encoder: str, k: int, block: int, batch: int, device: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    if not 1 <= k < len(rows) or block < 1:
        raise ValueError("Choose 0 < k < record count and block > 0")
    per_case = [[v.strip() for v in r["phenotypes_cleaned"]] for r in rows]
    phrases = sorted({v for group in per_case for v in group})
    model = SentenceTransformer(encoder, device=device)
    vectors = model.encode(phrases, batch_size=batch, normalize_embeddings=False, convert_to_numpy=True)
    lookup = dict(zip(phrases, vectors.astype(np.float32, copy=False)))
    matrix = np.stack([np.stack([lookup[t] for t in case]).mean(axis=0) for case in per_case])
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix /= np.where(norms == 0, 1.0, norms)

    pmid_to_rows: dict[int, list[int]] = {}
    for index, row in enumerate(rows):
        pmid_to_rows.setdefault(int(row["pmid"]), []).append(index)
    if max(map(len, pmid_to_rows.values())) > len(rows) - k:
        raise ValueError("Too few other-PMID candidates for requested k")

    indices = np.empty((len(rows), k), dtype=np.int32)
    for start in range(0, len(rows), block):
        similarities = matrix[start : start + block] @ matrix.T
        for offset, sim in enumerate(similarities):
            i = start + offset
            sim[pmid_to_rows[int(rows[i]["pmid"])]] = -np.inf
            ix = np.argpartition(sim, -k)[-k:]
            indices[i] = ix[np.argsort(sim[ix])[::-1]]
        del similarities
    return indices


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="pritamdeka/S-PubMedBert-MS-MARCO")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--block", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    neighbors = retrieve(read_records(a.records), a.model, a.k, a.block, a.batch, a.device)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    with a.output.open("xb") as fp:
        np.save(fp, neighbors)
