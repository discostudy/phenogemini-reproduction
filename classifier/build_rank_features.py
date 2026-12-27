"""Compute per-PMID rank features from a per-topic RRF candidate pool."""
import argparse
import math
from pathlib import Path
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool", type=Path, required=True, help="TSV with columns: omim_id, pmid, rank")
    p.add_argument("--topn", type=int, default=5000)
    p.add_argument("--alpha-rank", type=float, default=1.0)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()

    d = pd.read_csv(a.pool, sep="\t")
    if not {"omim_id", "pmid", "rank"} <= set(d.columns):
        raise ValueError("Expected columns: omim_id, pmid, rank")

    d["rank_pct"] = d["rank"].map(lambda r: max(0.0, 1.0 - r / a.topn))
    d["rank_decay"] = d["rank"].map(lambda r: math.log1p(r) / math.log1p(a.topn))
    d[["rank_pct", "rank_decay"]] = d[["rank_pct", "rank_decay"]].round(6)

    out = d.groupby("pmid", as_index=False).agg(
        rank_pct_max=("rank_pct", "max"),
        rank_decay_max=("rank_decay", "max"),
    )
    out["s1"] = a.alpha_rank * out["rank_pct_max"]

    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.output, sep="\t", index=False)


if __name__ == "__main__":
    main()
