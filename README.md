# PhenoGemini Reproduction Pipeline

Source code and configurations for literature retrieval benchmarking, full-text extraction, case-report classification, PG-EL phenotype standardization, and PhenoGemini-LLM distributed training.

Related resources: [Web Portal](https://phenogemini.org) · [Inference Repository](https://github.com/discostudy/phenogemini) · [Model Weights on Hugging Face](https://huggingface.co/DISCOStudy/PhenoGemini) · [PhenoGemini Atlas v1.0 on Zenodo (DOI: 10.5281/zenodo.25592253)](https://doi.org/10.5281/zenodo.25592253)

## Directory Structure

- `benchmark/`: local reconstruction of the HGMD-OMIM reference set from licensed exports and retrieval-recall evaluation.
- `extraction/`: GPT-4.1 extraction prompt, JSON validation schema, and OpenAI Responses API (`file_search`) client.
- `classifier/`: 11-feature hybrid case-report classifier (keyword indicator, rank/retrieval feature builders, PubMedBERT cross-encoder fine-tuning/scoring, and Platt-calibrated gradient boosting).
- `pgel/`: Multi-channel PhenoGemini Entity Linking (SapBERT dense retrieval, TF-IDF lexical retrieval, MiniLM cross-encoder reranking, and HPO ontology depth scoring).
- `training/`: Twin-Patient neighbor retrieval, prompt stream preparation, Qwen3-30B-A3B vocabulary/MoE expansion, and FSDP v1 distributed training (`full/` and `temporal/`).

## Environment

For local curation, classification, and PG-EL standardization (Linux, Python 3.12):

```bash
python -m pip install -r requirements.txt
```

For multi-node GPU post-training (`training/`), use the NVIDIA NGC PyTorch 25.08 container environment with `training/requirements.txt` and a matching `flash-attn==2.7.4` CUDA build.

## Usage

### 1. Extraction

Build a request payload locally (`--dry-run`) or run full-text extraction with `OPENAI_API_KEY`:

```bash
python extraction/extract.py --pdf article.pdf --dry-run --output outputs/request.json
OPENAI_API_KEY=... python extraction/extract.py --pdf article.pdf --output outputs/extracted.json
```

### 2. Case-Report Classifier

```bash
# Compute per-PMID rank statistics and merge multi-view retrieval scores
python classifier/build_rank_features.py --pool topic_pool.tsv --output rank_features.tsv
python classifier/build_retrieval_features.py --split dev --base-tsv dev_base.tsv --run-root runs_fused --out-tsv dev_features.tsv
python classifier/build_retrieval_features.py --split test --base-tsv test_base.tsv --run-root runs_fused --out-tsv test_features.tsv

# Fine-tune and score the PubMedBERT cross-encoder
python classifier/train_encoder.py --dev-tsv dev_pairs.tsv --test-tsv test_pairs.tsv --out-dir outputs/encoder
python classifier/score_cross_encoder.py --pairs candidate_pairs.tsv --model outputs/encoder/model --output candidate_rerank.tsv

# Train and apply the 11-feature calibrated HistGradientBoosting classifier
python classifier/train_hybrid_classifier.py \
  --dev-feat dev_features.tsv --dev-rerank outputs/encoder/scores_dev.tsv \
  --test-feat test_features.tsv --test-rerank outputs/encoder/scores_test.tsv \
  --out-dir outputs/classifier

python classifier/score.py \
  --model outputs/classifier/model.joblib \
  --features candidate_features.tsv \
  --output outputs/predictions.tsv
```

### 3. PG-EL Phenotype Standardization

Map newline-delimited English phenotype phrases against `hp.json`:

```bash
python pgel/map_phrases.py \
  --input phrases.txt \
  --hpo hp.json \
  --embedding-cache outputs/hp_terms_embeddings.npy \
  --output outputs/mapped.jsonl
```

### 4. PhenoGemini-LLM Training

Prepare `records.jsonl` with fields `patient_uid`, `pmid`, `entrez_gene_id`, `phenotypes_cleaned` (non-empty list of strings), and `train_temporal` (boolean, required when `--split temporal`).

```bash
# 1. Retrieve same-PMID-masked top-100 Twin-Patient neighbors
python training/retrieve.py --records work/records.jsonl --output work/top100.npy

# 2. Build token-budgeted training prompts (full or temporal)
python training/prepare.py \
  --records work/records.jsonl \
  --neighbors work/top100.npy \
  --tokenizer /path/to/Qwen3-30B-A3B-Thinking-2507 \
  --split full \
  --output work/train.pkl

# 3. Initialize expanded vocabulary and 8 added experts per MoE layer
mkdir -p run_full && cd run_full
export PHG_BASE=/path/to/Qwen3-30B-A3B-Thinking-2507
export PHG_TRAIN_PKL=/absolute/path/to/work/train.pkl
python /path/to/phenogemini-reproduction/training/full/init.py

# 4. Launch distributed FSDP training on each node (NODE_RANK=0..7 for full, 0..3 for temporal)
export MASTER_ADDR=coordinator-host
export NODE_RANK=0
bash /path/to/phenogemini-reproduction/training/launch.sh full
```

### 5. HGMD-OMIM Retrieval Benchmark

Reconstruct the HGMD-OMIM Mendelian reference set locally from licensed HGMD v2022.4 (`hgmd.json`, records containing `hgmd_gene_symbol` and `hgmd_primary_pubmed`) and OMIM 2024-09-01 (`omim.json`, OMIM entry records containing `mimNumber`, `status`, `prefix`, `titles`, and `geneMap`) exports, and evaluate pre-rescue candidate retrieval recall:

```bash
python benchmark/build_hgmd_omim_reference.py \
  --hgmd /path/to/hgmd.json \
  --omim /path/to/omim.json \
  --pubmed-years /path/to/pubmed_years.tsv \
  --out-dir /path/to/reference_out \
  --verify-paper

python benchmark/evaluate_retrieval_recall.py \
  --reference /path/to/reference_out/reference_topic_pmids.tsv \
  --candidates /path/to/candidates.tsv
```

Passing `--pubmed-years` (`pmid` and `year` columns from the 2024-11-25 PubMed baseline) additionally writes the temporal retrieval-validation splits (`dev_gene_pmids.tsv` for <=2019, N = 64,019 PMIDs; `test_gene_pmids.tsv` for >=2020, N = 13,023 PMIDs; 77,042 snapshot PMIDs out of 77,173 gene-mapped primary PMIDs) alongside the confirmed Mendelian phenotype reference set (`reference_pmids.tsv` and `reference_topic_pmids.tsv`: 72,391 PMIDs across 4,671 genes and 6,318 OMIM entries, corresponding to 95.63% [69,226 / 72,391] topic-matched recall and 95.76% [69,323 / 72,391] PMID-level recall on the alpha = 0.6 candidate pool).

Topic-matched recall counts each reference PMID once if it was retrieved under any topic in the reference set. A PMID list without topic IDs supports only PMID-level recall.

## License

See `LICENSE` and `THIRD_PARTY_NOTICES.md`.
