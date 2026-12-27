"""Score candidate topic-document pairs with a trained 11-feature hybrid classifier."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

try:
    from classifier.keyword_rule import rule_pass
except ImportError:
    from keyword_rule import rule_pass

REQUIRED_COLS = [
    "s1",
    "rank_pct_max",
    "rank_decay_max",
    "rerank_prob",
    "rule_pass",
    "rrf_score",
    "bm25_score",
    "mpnet_score",
]


def score(df: pd.DataFrame, model: dict) -> pd.DataFrame:
    x = df.copy()
    if "rule_pass" not in x.columns and "document_text" in x.columns:
        x["rule_pass"] = x["document_text"].fillna("").map(rule_pass)
    for col in REQUIRED_COLS:
        x[col] = pd.to_numeric(x[col], errors="raise").fillna(0.0)
    x["jtak_text_len"] = 0.0
    x["jtak_text_len_log"] = 0.0
    p = x["rerank_prob"].clip(1e-6, 1.0 - 1e-6)
    x["rerank_logit"] = np.log(p / (1.0 - p))
    if len(model["feature_cols"]) != 11:
        raise ValueError("Expected 11-feature classifier model")
    v = x[model["feature_cols"]].to_numpy(dtype=np.float32)
    raw = model["model"].predict_proba(v)[:, 1]
    y = model["calibrator"].predict_proba(raw[:, None])[:, 1]
    return x[["omim_id", "pmid"]].assign(
        score=y,
        prediction=np.where(y >= model["threshold"], "positive", "negative"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "model", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    pred = score(pd.read_csv(a.features, sep="\t", float_precision="round_trip"), joblib.load(a.model))
    a.output.parent.mkdir(exist_ok=True, parents=True)
    pred.to_csv(a.output, index=False, sep="\t")
