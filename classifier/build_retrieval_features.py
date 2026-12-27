#!/usr/bin/env python3
"""Attach multi-view retrieval features (RRF, BM25, MPNet) to candidate tables."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

DEFAULT_RUN_SPECS: List[Tuple[str, str]] = [
    ("rrf", "rrf_bm25_anserini_mpnet.top5000.tsv"),
    ("bm25", "bm25_anserini_views_fused.top5000.tsv"),
    ("mpnet", "mpnet_views_fused.top5000.tsv"),
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Attach multi-view retrieval features to candidate tables")
    ap.add_argument('--split', required=True, choices=['dev', 'test'])
    ap.add_argument('--base-tsv', required=True)
    ap.add_argument('--out-tsv', required=True)
    ap.add_argument('--run-root', default='runs_fused')
    ap.add_argument('--run-spec', nargs='*', help='prefix=filename override list')
    ap.add_argument('--chunksize', type=int, default=200000, help='Chunk size when streaming TSVs')
    return ap.parse_args()


def parse_run_spec(raw: Iterable[str] | None) -> List[Tuple[str, str]]:
    if not raw:
        return DEFAULT_RUN_SPECS
    specs: List[Tuple[str, str]] = []
    for item in raw:
        if '=' not in item:
            raise SystemExit(f'Invalid run spec: {item} (expected prefix=filename)')
        prefix, fname = item.split('=', 1)
        specs.append((prefix.strip(), fname.strip()))
    return specs


def _normalize_run_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    df = chunk.copy()
    if 'pmid' in df.columns:
        df['pmid'] = df['pmid'].astype(str)
    elif 'doc_id' in df.columns:
        df['pmid'] = df['doc_id'].astype(str)
    else:
        raise ValueError('Run chunk missing doc column')
    df['pmid'] = df['pmid'].str.replace('PM:', '', regex=False).astype('int64')
    if 'omim_id' not in df.columns:
        if 'query_id' not in df.columns:
            raise ValueError('Run chunk missing query_id/omim_id')
        df['omim_id'] = df['query_id'].astype(str).str.split('#', n=1, expand=True)[0]
    return df[['omim_id', 'pmid', 'score']]


def load_run_features(path: Path, prefix: str, target_pmids: set[int], target_omims: set[str], chunksize: int) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f'Run file not found: {path}')
    collected: List[pd.DataFrame] = []
    reader = pd.read_csv(path, sep='\t', chunksize=chunksize)
    iterator = reader if tqdm is None else tqdm(reader, desc=f"{prefix} chunks", unit="chunk")
    for chunk in iterator:
        norm = _normalize_run_chunk(chunk)
        norm = norm[(norm['pmid'].isin(target_pmids)) & (norm['omim_id'].isin(target_omims))]
        if not norm.empty:
            collected.append(norm)
    if not collected:
        return pd.DataFrame(columns=['omim_id', 'pmid', f'{prefix}_score', f'{prefix}_rank', f'{prefix}_hits', f'{prefix}_score_mean', f'{prefix}_score_sum'])

    run_df = pd.concat(collected, ignore_index=True)
    run_df['score'] = run_df['score'].astype(float)
    run_df['rank_tmp'] = run_df.groupby('omim_id')['score'].rank(method='first', ascending=False)

    agg = run_df.groupby(['omim_id', 'pmid']).agg(
        **{
            f'{prefix}_score': ('score', 'max'),
            f'{prefix}_rank': ('rank_tmp', 'min'),
            f'{prefix}_hits': ('score', 'size'),
            f'{prefix}_score_mean': ('score', 'mean'),
            f'{prefix}_score_sum': ('score', 'sum'),
        }
    ).reset_index()
    return agg


def main() -> None:
    args = parse_args()
    run_specs = parse_run_spec(args.run_spec)

    base_df = pd.read_csv(args.base_tsv, sep='\t')
    base_df['pmid'] = base_df['pmid'].astype('int64')
    base_df['omim_id'] = base_df['omim_id'].astype(str)

    target_pmids = set(map(int, base_df['pmid'].unique()))
    target_omims = set(base_df['omim_id'].unique())

    for prefix, fname in run_specs:
        run_path = Path(args.run_root) / fname
        print(f"[INFO] merge {prefix} from {run_path}")
        features = load_run_features(run_path, prefix, target_pmids, target_omims, args.chunksize)
        print(f"[INFO] {prefix} features rows={len(features)}")
        base_df = base_df.merge(features, on=['omim_id', 'pmid'], how='left')

    fill_values: Dict[str, float] = {}
    for col in base_df.columns:
        if col.endswith('_score') or col.endswith('_score_mean') or col.endswith('_score_sum'):
            fill_values[col] = 0.0
        elif col.endswith('_rank'):
            fill_values[col] = 6000.0
        elif col.endswith('_hits'):
            fill_values[col] = 0.0

    if fill_values:
        base_df = base_df.fillna(fill_values)

    out_path = Path(args.out_tsv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_df.to_csv(out_path, sep='\t', index=False)
    print(f'[OK] wrote {out_path} ({len(base_df)} rows, cols={len(base_df.columns)})')


if __name__ == '__main__':
    main()
