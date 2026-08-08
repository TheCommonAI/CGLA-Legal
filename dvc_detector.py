"""Demand Vector Cloud (DVC) detection — logs coverage gaps, never decides them.

Measured on a copy of legal_graph.db (hybrid_graph_test.py, 2026-08-08):
nearest-node embedding similarity separates "in scope but the graph has
nothing" from "actually in scope" with AUC 0.844. It does NOT separate
in-scope from other-state questions (AUC 0.536, no signal) — jurisdiction is
not a semantic property of the question text, an embedding cannot recover it,
and the existing keyword place-name guard is the correct tool for that job.

So this module has exactly one job: when the entailment/keyword pipeline
already independently decided a question has no matching fact (nothing else
changes), record how close the nearest graph node was. A cluster of low-
similarity misses in one area is a demand-driven signal for where to extend
the graph next — the same mechanism the network-level Demand Vector Cloud
concept describes, one layer down, applied to a single graph instead of a
network of specialists.

HARD BOUNDARY: nothing here ever supplies a fact, an outcome, or a "close
enough" match into traversal. Embedding similarity proposes a candidate
start point / logs a gap; it never substitutes for a real edge. Traversal
must only ever follow edges that actually exist in the graph.
"""
import json
import os
import threading
import time
from typing import Optional

_MODEL = None
_MODEL_LOCK = threading.Lock()
_NODE_CACHE: Optional[tuple] = None  # (fingerprint, node_names, node_matrix)

DVC_LOG_PATH = os.environ.get(
    "DVC_LOG_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "dvc_log.jsonl"),
)


def _embeddings_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


def _get_model():
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                from sentence_transformers import SentenceTransformer
                _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


def _humanise(node: str) -> str:
    return node.replace("_", " ")


def _node_texts(cg):
    """One text per graph node: curated description where one exists (far
    richer signal), the un-snake-cased name otherwise."""
    try:
        from fact_library import FACT_DESCRIPTIONS as FD
    except Exception:
        FD = {}
    nodes = sorted(cg.graph.nodes())
    texts = []
    for n in nodes:
        d = FD.get(n, {})
        desc = d.get("desc") if isinstance(d, dict) else None
        texts.append(f"{_humanise(n)}. {desc}" if desc else _humanise(n))
    return nodes, texts


def _corpus(cg):
    """Cache node embeddings for the life of the process, keyed on node count
    as a cheap fingerprint — cheap to recompute, and wrong to serve stale
    embeddings after a reseed."""
    global _NODE_CACHE
    import numpy as np
    fp = cg.node_count if hasattr(cg, "node_count") else len(cg.graph.nodes())
    if _NODE_CACHE is not None and _NODE_CACHE[0] == fp:
        return _NODE_CACHE[1], _NODE_CACHE[2]
    nodes, texts = _node_texts(cg)
    model = _get_model()
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    _NODE_CACHE = (fp, nodes, emb)
    return nodes, emb


def log_coverage_gap(question: str, cg, jurisdiction: str = "SA") -> Optional[dict]:
    """Compute nearest-node similarity for a question the pipeline already
    decided is out of scope for reasons OTHER than jurisdiction, and append it
    to the DVC log. Never raises into the caller — a logging failure must not
    break a live query. Returns the logged record, or None if it could not
    compute one (e.g. embeddings unavailable).

    Caller contract: only call this on the genuine "nothing matched" path,
    never on the jurisdiction/other-state guard. See module docstring for why.
    """
    if not _embeddings_available():
        return None
    try:
        nodes, emb = _corpus(cg)
        if not nodes:
            return None
        model = _get_model()
        q_emb = model.encode([question], normalize_embeddings=True,
                             show_progress_bar=False)[0]
        sims = emb @ q_emb
        i = int(sims.argmax())
        record = {
            "ts": time.time(),
            "question": question,
            "jurisdiction": jurisdiction,
            "nearest_node": nodes[i],
            "similarity": round(float(sims[i]), 4),
        }
        with open(DVC_LOG_PATH, "a") as f:
            f.write(json.dumps(record) + "\n")
        return record
    except Exception as e:
        print(f"[dvc] coverage-gap logging failed (non-fatal): {e}")
        return None
