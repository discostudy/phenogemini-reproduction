#!/usr/bin/env python3
"""Build the HGMD-OMIM retrieval reference sets from local licensed exports."""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

EXCLUDED_TITLE_RE = re.compile(
    r"susceptib|somatic|cancer|carcin|tumou?r|neoplasm|malignan|predispos|risk",
    re.IGNORECASE,
)

PAPER_COUNTS = {
    "Mapped primary PMIDs": 77173,
    "Mapped gene-PMID pairs": 141077,
    "Reference PMIDs": 72391,
    "Reference genes": 4671,
    "Reference phenotype topics": 6318,
    "Reference gene-PMID pairs": 118815,
    "Reference topic-PMID pairs": 250054,
}

PAPER_SPLIT_COUNTS = {
    "Snapshot PMIDs with year": 77042,
    "Development PMIDs (<=2019)": 64019,
    "Test PMIDs (>=2020)": 13023,
}


def load_json_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        rows = json.load(f)
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"Expected a non-empty JSON array of objects in {path}")
    return rows


def select_mendelian_phenotype_topics(entries: list[dict]) -> set[int]:
    titles: dict[int, str] = {}
    for primary_pass in (True, False):
        for entry in entries:
            mid = entry.get("mimNumber")
            if mid is None or entry.get("status") != "live":
                continue
            prefix = entry.get("prefix")
            if primary_pass:
                if prefix not in {"#", "%"}:
                    continue
            else:
                has_flag = any(
                    entry.get(k) and str(entry[k]).lower() != "false"
                    for k in ("clinicalSynopsisExists", "phenotypeMapExists")
                )
                if prefix is not None or not (
                    has_flag or "clinicalSynopsis" in entry or "phenotypeMapList" in entry
                ):
                    continue
            title = ((entry.get("titles") or {}).get("preferredTitle") or "").strip()
            if not titles.get(int(mid)):
                titles[int(mid)] = title
    return {mid for mid, title in titles.items() if not EXCLUDED_TITLE_RE.search(title)}


def load_omim_index(path: Path) -> tuple[dict[str, int], dict[int, set[int]]]:
    entries = load_json_records(path)
    eligible_topics = select_mendelian_phenotype_topics(entries)
    symbol_to_gene: dict[str, int] = {}
    gene_to_topics: dict[int, set[int]] = defaultdict(set)

    for entry in entries:
        gene_map = entry.get("geneMap")
        if not isinstance(gene_map, dict) or not entry.get("mimNumber"):
            continue
        gene_mim = int(entry["mimNumber"])
        symbol = gene_map.get("approvedGeneSymbols")
        if symbol:
            symbol_to_gene[symbol] = gene_mim
        for item in gene_map.get("phenotypeMapList") or []:
            topic_mim = (item.get("phenotypeMap") or {}).get("phenotypeMimNumber")
            if topic_mim and int(topic_mim) in eligible_topics:
                gene_to_topics[gene_mim].add(int(topic_mim))

    if not symbol_to_gene or not gene_to_topics:
        raise ValueError("Failed to parse OMIM geneMap symbols or phenotype links")
    return symbol_to_gene, gene_to_topics


def load_hgmd_gene_pmids(path: Path, symbol_to_gene: dict[str, int]) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for row in load_json_records(path):
        gene_mim = symbol_to_gene.get(row.get("hgmd_gene_symbol"))
        pmid = str(row.get("hgmd_primary_pubmed", ""))
        if gene_mim and pmid.isascii() and pmid.isdigit() and int(pmid) > 0:
            pairs.add((gene_mim, int(pmid)))
    if not pairs:
        raise ValueError("No matched records found; check hgmd_gene_symbol and hgmd_primary_pubmed")
    return pairs


def load_pubmed_years(path: Path, target_pmids: set[int]) -> dict[int, int]:
    years: dict[int, int] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if not {"pmid", "year"}.issubset(reader.fieldnames or []):
            raise ValueError("PubMed year TSV must contain 'pmid' and 'year' columns")
        for row in reader:
            pmid = int(row["pmid"].strip().removeprefix("PM:"))
            if pmid not in target_pmids or not (row["year"] or "").strip():
                continue
            year = int(row["year"])
            if not 1000 <= year <= 9999 or (pmid in years and years[pmid] != year):
                raise ValueError(f"Invalid or conflicting year at line {reader.line_num}")
            years[pmid] = year
    return years


def write_tsv(path: Path, header: list[str], rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hgmd", required=True, type=Path, help="Path to HGMD v2022.4 JSON export")
    parser.add_argument("--omim", required=True, type=Path, help="Path to OMIM (2024-09-01) JSON export")
    parser.add_argument("--pubmed-years", type=Path, help="Optional PubMed (2024-11-25) pmid/year TSV")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for reference TSVs")
    parser.add_argument("--verify-paper", action="store_true", help="Verify counts against manuscript totals")
    args = parser.parse_args()

    symbol_to_gene, gene_to_topics = load_omim_index(args.omim)
    all_pairs = load_hgmd_gene_pmids(args.hgmd, symbol_to_gene)
    all_pmids = {p for _, p in all_pairs}
    ref_gene_pairs = {(g, p) for g, p in all_pairs if g in gene_to_topics}
    ref_topic_pairs = {(t, p) for g, p in ref_gene_pairs for t in gene_to_topics[g]}
    ref_pmids = {p for _, p in ref_topic_pairs}

    observed = {
        "Mapped primary PMIDs": len(all_pmids),
        "Mapped gene-PMID pairs": len(all_pairs),
        "Reference PMIDs": len(ref_pmids),
        "Reference genes": len({g for g, _ in ref_gene_pairs}),
        "Reference phenotype topics": len({t for t, _ in ref_topic_pairs}),
        "Reference gene-PMID pairs": len(ref_gene_pairs),
        "Reference topic-PMID pairs": len(ref_topic_pairs),
    }
    expected_map = dict(PAPER_COUNTS)

    tables = {"gene_pmids": all_pairs, "reference_gene_pmids": ref_gene_pairs}
    if args.pubmed_years:
        years = load_pubmed_years(args.pubmed_years, all_pmids)
        dev_pmids = {p for p, y in years.items() if y <= 2019}
        test_pmids = set(years) - dev_pmids
        observed["Snapshot PMIDs with year"] = len(years)
        observed["Development PMIDs (<=2019)"] = len(dev_pmids)
        observed["Test PMIDs (>=2020)"] = len(test_pmids)
        expected_map.update(PAPER_SPLIT_COUNTS)
        tables["dev_gene_pmids"] = {(g, p) for g, p in all_pairs if p in dev_pmids}
        tables["test_gene_pmids"] = {(g, p) for g, p in all_pairs if p in test_pmids}

    for label, count in observed.items():
        exp = expected_map[label]
        suffix = f" (expected {exp:,})" if args.verify_paper else ""
        print(f"{label}: {count:,}{suffix}")

    if args.verify_paper and any(observed[k] != expected_map[k] for k in observed):
        parser.error("Observed counts do not match manuscript totals; check snapshot versions.")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, pair_set in tables.items():
        write_tsv(out_dir / f"{name}.tsv", ["gene_omim", "pmid"], ((f"OMIM:{g}", p) for g, p in sorted(pair_set)))
    write_tsv(out_dir / "reference_topic_pmids.tsv", ["omim_id", "pmid"], ((f"OMIM:{t}", p) for t, p in sorted(ref_topic_pairs)))
    write_tsv(out_dir / "reference_pmids.tsv", ["pmid"], ((p,) for p in sorted(ref_pmids)))


if __name__ == "__main__":
    main()
