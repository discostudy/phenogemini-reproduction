#!/usr/bin/env python3
"""Evaluate candidate retrieval recall against the reconstructed HGMD-OMIM reference set."""
from __future__ import annotations

import argparse
import csv
from itertools import chain
from pathlib import Path


def parse_positive_id(raw: str, prefix: str) -> int:
    digits = raw.strip().removeprefix(prefix)
    if not digits.isascii() or not digits.isdigit() or int(digits) <= 0:
        raise ValueError(f"Invalid identifier: {raw!r}")
    return int(digits)


def iter_topic_pmid_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        nonempty = (row for row in reader if row and any(cell.strip() for cell in row))
        first = next(nonempty, None)
        if first is None:
            return

        header = [c.strip().lower() for c in first]
        if "pmid" in header or "doc_id" in header:
            p_idx = header.index("pmid" if "pmid" in header else "doc_id")
            t_idx = next((header.index(h) for h in ("omim_id", "topic", "topic_id", "query_id") if h in header), None)
            if "gene_omim" in header and t_idx is None:
                raise ValueError("Pass reference_topic_pmids.tsv (with omim_id) for topic-matched recall")
        else:
            if len(first) not in (1, 2):
                raise ValueError("Expected 1 column (pmid) or 2 tab-separated columns (topic, pmid)")
            t_idx, p_idx = (None, 0) if len(first) == 1 else (0, 1)
            nonempty = chain([first], nonempty)

        for row in nonempty:
            if len(row) != len(first):
                raise ValueError(f"Malformed TSV row at line {reader.line_num}")
            topic = parse_positive_id(row[t_idx], "OMIM:") if t_idx is not None else None
            pmid = parse_positive_id(row[p_idx], "PM:")
            yield topic, pmid


def evaluate_recall(reference_path: Path, candidates_path: Path) -> None:
    ref_pairs = set(iter_topic_pmid_rows(reference_path))
    if not ref_pairs:
        raise ValueError("Reference table is empty")

    ref_pmids = {p for _, p in ref_pairs}
    ref_topics = {t for t, _ in ref_pairs}
    has_topics = None not in ref_topics

    retrieved_pmids: set[int] = set()
    topic_matched_pmids: set[int] = set()

    for topic, pmid in iter_topic_pmid_rows(candidates_path):
        retrieved_pmids.add(pmid)
        if topic is None:
            has_topics = False
        elif pmid in ref_pmids and topic in ref_topics:
            topic_matched_pmids.add(pmid)

    total = len(ref_pmids)
    pmid_hits = len(ref_pmids & retrieved_pmids)
    print(f"Unique candidate PMIDs: {len(retrieved_pmids):,}")
    print(f"PMID-level recall: {pmid_hits:,}/{total:,} ({100.0 * pmid_hits / total:.2f}%)")
    if has_topics and retrieved_pmids:
        tm_hits = len(topic_matched_pmids)
        print(f"Topic-matched recall: {tm_hits:,}/{total:,} ({100.0 * tm_hits / total:.2f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Path to reference_topic_pmids.tsv")
    parser.add_argument("--candidates", type=Path, required=True, help="Candidate PMID list or topic-PMID TSV")
    args = parser.parse_args()
    evaluate_recall(args.reference, args.candidates)


if __name__ == "__main__":
    main()
