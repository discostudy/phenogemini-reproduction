from __future__ import annotations
import logging
from pathlib import Path
from typing import Any,Dict,List,Optional,Tuple
from .candidate_generator import CandidateGenerator
from .candidate_ranker import CandidateRanker,FusionWeights
from .reranker import BaseReranker
from .config import PipelineConfig
from .hpo_loader import HPOTerm
LOGGER=logging.getLogger(__name__)
def _compute_hpo_depths_from_json(path: Path, root_id: str = "HP:0000118") -> Dict[str, float]:
    import json as _json
    from collections import deque

    def _convert_id(raw_id: str) -> Optional[str]:
        if raw_id.startswith("HP:"):
            return raw_id
        if raw_id.startswith("http://purl.obolibrary.org/obo/HP_"):
            tail = raw_id.rsplit("/", 1)[-1]
            return tail.replace("_", ":")
        return None

    payload = _json.loads(path.read_text(encoding="utf-8"))
    graphs = payload.get("graphs") or []
    if graphs:
        edges = []
        for g in graphs:
            edges.extend(g.get("edges", []) or [])
    else:
        edges = payload.get("edges", []) or []

    def _is_is_a(pred: str) -> bool:
        p = (pred or "").lower()
        return (
            p.endswith("is_a") or p.endswith("#is_a") or p.endswith("subclassof") or p.endswith("#subclassof") or ":is_a" in p or "subclass" in p
        )

    parent2children: Dict[str, set] = {}
    nodes = set()
    for e in edges:
        sub = _convert_id(str(e.get("sub"))) if e.get("sub") else None
        obj = _convert_id(str(e.get("obj"))) if e.get("obj") else None
        pred = str(e.get("pred", ""))
        if not sub or not obj:
            continue
        nodes.add(sub); nodes.add(obj)
        if not _is_is_a(pred):
            continue
        parent2children.setdefault(obj, set()).add(sub)

    if root_id not in nodes and "HP:0000001" in nodes:
        root_id = "HP:0000001"

    depth_int: Dict[str, int] = {}
    q: deque[str] = deque()
    depth_int[root_id] = 0
    q.append(root_id)
    while q:
        u = q.popleft()
        for v in parent2children.get(u, ()):  # children of u
            nd = depth_int[u] + 1
            if v in depth_int:
                if nd < depth_int[v]:
                    depth_int[v] = nd
                continue
            depth_int[v] = nd
            q.append(v)

    if not depth_int:
        return {}
    max_d = max(depth_int.values()) or 1
    depths: Dict[str, float] = {k: (v / max_d) for k, v in depth_int.items()}
    for n in nodes:
        depths.setdefault(n, 0.0)
    return depths

def build_generator(cfg: PipelineConfig, terms: List[HPOTerm]) -> CandidateGenerator:
    gen_cfg = cfg.candidate_cfg
    emb_cfg = cfg.embedding_cfg
    idx_cfg = cfg.index_cfg
    generator = CandidateGenerator(
        terms=terms,
        embedding_top_k=int(gen_cfg.get("embedding_top_k", 25)),
        include_priors=bool(gen_cfg.get("include_priors", True)),
        embed_model=emb_cfg.get("name", "cambridgeltl/SapBERT-from-PubMedBert-fulltext"),
        encode_device=emb_cfg.get("device", "cpu"),
        similarity_device=emb_cfg.get("similarity_device"),
        cache_path=cfg.hpo_embedding_cache,
        multi_gpu_devices=emb_cfg.get("multi_gpu_devices"),
        label_only=bool(idx_cfg.get("label_only", True)),
        min_syn_len=int(idx_cfg.get("min_syn_len", 3)),
        lexical_config=cfg.raw.get("lexical", {}),
    )
    return generator

def build_ranker(cfg: PipelineConfig) -> CandidateRanker:
    fusion_cfg = cfg.fusion_cfg
    weights = FusionWeights(
        lexical=float(fusion_cfg.get("lexical_weight", 0.45)),
        embedding=float(fusion_cfg.get("embedding_weight", 0.45)),
        cross=float(fusion_cfg.get("cross_weight", 0.0)),
        prior=float(fusion_cfg.get("prior_weight", 0.10)),
        ontology=float(cfg.ontology_cfg.get("depth_weight", 0.0)),
        accept_threshold=float(fusion_cfg.get("accept_threshold", 0.6)),
        review_threshold=float(fusion_cfg.get("review_threshold", 0.45)),
    )
    keep_top_k = int(cfg.output_cfg.get("keep_top_k", 3))
    depth_map: Dict[str, float] | None = None
    if bool(cfg.ontology_cfg.get("enable", False)) and cfg.hpo_format.lower() == "json":
        root_id = cfg.ontology_cfg.get("root_id", "HP:0000118")
        try:
            depth_map = _compute_hpo_depths_from_json(cfg.hpo_path, root_id=root_id)
            LOGGER.info("Loaded HPO depth map with %d nodes (root=%s)", len(depth_map), root_id)
        except Exception as exc:
            LOGGER.warning("Failed to compute HPO depths: %s", exc)
            depth_map = None
    return CandidateRanker(weights, keep_top_k=keep_top_k, depth_map=depth_map)

