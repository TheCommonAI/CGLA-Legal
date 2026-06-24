"""Synthetic training loop for CGLA-Legal.

Generates question-answer pairs for every legal topic, runs them through
query_legal_graph(), then:
  - Correct answer  → strengthen_edge() on the traversed path (+0.05)
  - Outside scope   → logs as a gap; optionally auto-patches with new edges
  - Wrong answer    → weaken_edge() on the wrong path (-0.1)

Run after expand.py to verify and reinforce newly added edges.

Usage:
  python3 train.py                    # train all topics, 10 questions each
  python3 train.py --topic sa_repairs # one topic only
  python3 train.py --n 20             # 20 questions per topic
  python3 train.py --dry-run          # generate questions, don't update graph
  python3 train.py --patch            # auto-add missing edges for gaps
  python3 train.py --report           # print final accuracy report
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from causal_graph import LegalCausalGraph
from query import query_legal_graph
from seed import seed_legal_priors

# ---------------------------------------------------------------------------
# Topic descriptions used when generating synthetic QA pairs
# The same TOPICS dict from expand.py defines the areas; we import it here.
# ---------------------------------------------------------------------------

try:
    from expand import TOPICS
except ImportError:
    TOPICS = {}

# ---------------------------------------------------------------------------
# LLM call (same pattern as query.py / expand.py)
# ---------------------------------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/generate"

def _call_llm(prompt: str, max_tokens: int = 2048) -> Optional[str]:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if api_key:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
            msg = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text
        except Exception as e:
            print(f"  [Anthropic error] {e}", file=sys.stderr)

    try:
        import requests as _req
        resp = _req.post(
            OLLAMA_URL,
            json={
                "model":  os.environ.get("LLM_MODEL", "qwen2.5-coder:7b"),
                "prompt": prompt,
                "stream": False,
                "options": {"num_ctx": 4096},
            },
            timeout=120,
        )
        return resp.json().get("response", "")
    except Exception as e:
        print(f"  [Ollama error] {e}", file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# QA generation prompt
# ---------------------------------------------------------------------------

QA_GENERATION_PROMPT = """You are a South Australian community legal centre caseworker.

Generate {n} realistic question-and-answer pairs for the following legal topic.
Each pair should be a question a member of the public might ask and the expected legal outcome.

TOPIC: {label}
JURISDICTION: {jurisdiction}
STATUTE: {statute}

Rules:
- Questions must be in plain English (as a member of the public would ask)
- Expected outcomes must be short snake_case strings (e.g. "tenant_entitled_to_cost_reimbursement")
- Cover a range of scenarios: clear-cut cases, edge cases, threshold cases
- Include both favourable and unfavourable outcomes
- Do NOT use legal jargon in the questions

Return ONLY a JSON array:
[
  {{"question": "My landlord hasn't fixed the broken heater for 4 weeks. What can I do?", "expected_outcome": "tenant_entitled_to_arrange_urgent_repair"}},
  {{"question": "I want to move out early from my lease because my landlord keeps entering without notice. Am I allowed to?", "expected_outcome": "tenant_may_terminate_for_breach"}}
]"""


def generate_qa_pairs(topic: Dict[str, Any], n: int) -> List[Dict[str, str]]:
    prompt = QA_GENERATION_PROMPT.format(
        n=n,
        label=topic["label"],
        jurisdiction=topic["jurisdiction"],
        statute=topic["statute"],
    )
    text = _call_llm(prompt)
    if not text:
        return []

    text = text.strip()
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):]
            if text.endswith("```"):
                text = text[:-3]
            break

    start = text.find("[")
    end   = text.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        pairs = json.loads(text[start : end + 1])
        return [p for p in pairs if isinstance(p, dict) and "question" in p and "expected_outcome" in p]
    except json.JSONDecodeError:
        return []


# ---------------------------------------------------------------------------
# Edge patching prompt — called when outcome is outside_scope
# ---------------------------------------------------------------------------

PATCH_PROMPT = """A legal question returned "outside_scope" in a causal graph system.

QUESTION: {question}
TOPIC: {label} ({jurisdiction})
STATUTE: {statute}
EXPECTED OUTCOME: {expected_outcome}

The graph did not contain edges to reach this outcome.
Generate 5-10 causal edges that would allow the graph to answer this question correctly.

Return ONLY a JSON array of edges:
[
  {{"cause": "landlord_fails_to_repair_within_reasonable_time", "effect": "urgent_repair_threshold_met", "confidence": 0.85, "condition": null, "statute": "Residential Tenancies Act 1995 (SA) s68"}},
  {{"cause": "urgent_repair_threshold_met", "effect": "tenant_entitled_to_arrange_urgent_repair", "confidence": 0.9, "condition": null, "statute": "Residential Tenancies Act 1995 (SA) s68(3)"}}
]"""


def patch_gap(
    question: str,
    expected_outcome: str,
    topic: Dict[str, Any],
    cg: LegalCausalGraph,
) -> int:
    """Auto-generate and insert edges for a gap. Returns number of edges added."""
    prompt = PATCH_PROMPT.format(
        question=question,
        label=topic["label"],
        jurisdiction=topic["jurisdiction"],
        statute=topic["statute"],
        expected_outcome=expected_outcome,
    )
    text = _call_llm(prompt)
    if not text:
        return 0

    text = text.strip()
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):]
            if text.endswith("```"):
                text = text[:-3]
            break
    start = text.find("[")
    end   = text.rfind("]")
    if start == -1 or end == -1:
        return 0
    try:
        edges = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return 0

    added = 0
    new_edges = []
    for e in edges:
        if not isinstance(e, dict):
            continue
        cause  = (e.get("cause", "") or "").lower().replace(" ", "_")
        effect = (e.get("effect", "") or "").lower().replace(" ", "_")
        if not cause or not effect:
            continue
        key = (e.get("condition") or None) or "none"
        if cg.graph.has_edge(cause, effect, key=key):
            continue
        new_edges.append({
            "cause":       cause,
            "effect":      effect,
            "condition":   e.get("condition") or None,
            "confidence":  float(e.get("confidence", 0.7)),
            "provenance":  "training_patch",
            "jurisdiction": topic["jurisdiction"],
            "source":      str(e.get("statute", "")),
        })
        added += 1

    if new_edges:
        cg.seed(new_edges)

    return added


# ---------------------------------------------------------------------------
# Run training on one topic
# ---------------------------------------------------------------------------

TrainResult = Dict[str, Any]


def train_topic(
    topic_key: str,
    topic: Dict[str, Any],
    cg: LegalCausalGraph,
    n: int = 10,
    dry_run: bool = False,
    patch: bool = False,
) -> TrainResult:
    print(f"\n[{topic_key}] {topic['label']}")

    # Generate QA pairs
    print(f"  Generating {n} questions...", end="", flush=True)
    t0   = time.time()
    pairs = generate_qa_pairs(topic, n)
    print(f" {time.time()-t0:.1f}s → {len(pairs)} pairs")

    if not pairs:
        return {"topic": topic_key, "total": 0, "correct": 0, "outside_scope": 0, "wrong": 0, "patches": 0}

    correct       = 0
    outside_scope = 0
    wrong         = 0
    patches       = 0
    errors        = []

    for pair in pairs:
        question         = pair["question"]
        expected_outcome = pair["expected_outcome"].lower().replace(" ", "_")

        try:
            result = query_legal_graph(question, cg=cg)
        except Exception as e:
            print(f"  ERROR running query: {e}")
            continue

        actual_outcome = (result.get("outcome") or "outside_scope").lower()
        causal_path    = result.get("causal_path") or []
        raw_facts      = result.get("raw_facts") or []

        if actual_outcome == "outside_scope":
            outside_scope += 1
            mark = "GAP"
            if patch and not dry_run:
                added = patch_gap(question, expected_outcome, topic, cg)
                patches += added
                mark = f"GAP+PATCH({added})"
        elif actual_outcome == expected_outcome:
            correct += 1
            mark = "OK"
            # Strengthen the traversed path
            if not dry_run and causal_path:
                for step in causal_path:
                    cg.strengthen_edge(step["cause"], step["effect"], None)
        else:
            wrong += 1
            mark = f"WRONG(got={actual_outcome}, want={expected_outcome})"
            # Weaken edges that led to the wrong outcome
            if not dry_run and causal_path:
                for step in causal_path:
                    if step["effect"] == actual_outcome:
                        cg.weaken_edge(step["cause"], step["effect"], None)

        print(f"  [{mark}] {question[:80]}")

    if not dry_run and (correct > 0 or wrong > 0):
        cg.save()

    accuracy = correct / len(pairs) if pairs else 0
    print(f"  ── Accuracy {correct}/{len(pairs)} ({accuracy:.0%}) | gaps={outside_scope} wrong={wrong} patches={patches}")

    return {
        "topic":         topic_key,
        "total":         len(pairs),
        "correct":       correct,
        "outside_scope": outside_scope,
        "wrong":         wrong,
        "patches":       patches,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train CGLA-Legal causal graph with synthetic QA pairs")
    parser.add_argument("--topic",   help="Train a single topic by key")
    parser.add_argument("--n",       type=int, default=10, help="Questions per topic (default 10)")
    parser.add_argument("--dry-run", action="store_true", help="Run queries but don't update graph")
    parser.add_argument("--patch",   action="store_true", help="Auto-add missing edges for gaps")
    parser.add_argument("--report",  action="store_true", help="Print full accuracy table at end")
    args = parser.parse_args()

    db_path = os.path.join(os.path.dirname(__file__), "legal_graph.db")
    cg = LegalCausalGraph(db_path=db_path)
    cg.seed(seed_legal_priors())

    print(f"Graph before: {cg.node_count} nodes, {cg.edge_count} edges")

    topics_to_run: Dict[str, Any] = {}
    if args.topic:
        if args.topic not in TOPICS:
            print(f"Unknown topic '{args.topic}'. Run expand.py --list to see options.")
            sys.exit(1)
        topics_to_run = {args.topic: TOPICS[args.topic]}
    else:
        topics_to_run = TOPICS

    results: List[TrainResult] = []
    for key, topic in topics_to_run.items():
        r = train_topic(key, topic, cg, n=args.n, dry_run=args.dry_run, patch=args.patch)
        results.append(r)

    # Summary
    total   = sum(r["total"]   for r in results)
    correct = sum(r["correct"] for r in results)
    gaps    = sum(r["outside_scope"] for r in results)
    wrong   = sum(r["wrong"]   for r in results)
    patches = sum(r["patches"] for r in results)

    print(f"\n{'═'*60}")
    print(f"TRAINING COMPLETE")
    print(f"  Questions: {total}  |  Correct: {correct} ({correct/total:.0%} accuracy)" if total else "  No questions generated")
    print(f"  Gaps:      {gaps}   |  Wrong:   {wrong}   |  Patches added: {patches}")
    print(f"  Graph after: {cg.node_count} nodes, {cg.edge_count} edges")

    if args.report and results:
        print(f"\n{'─'*60}")
        print(f"{'TOPIC':<35} {'Q':>4} {'OK':>4} {'GAP':>5} {'WRONG':>6} {'ACC':>6}")
        print(f"{'─'*60}")
        for r in sorted(results, key=lambda x: x["correct"] / max(x["total"], 1)):
            acc = r["correct"] / max(r["total"], 1)
            print(f"{r['topic']:<35} {r['total']:>4} {r['correct']:>4} {r['outside_scope']:>5} {r['wrong']:>6} {acc:>5.0%}")


if __name__ == "__main__":
    main()
