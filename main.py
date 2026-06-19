"""CGLA-Legal: Causal Graph Learning Agent — South Australian Legal Domain.

Entry point for the full training loop:
  1. Seeds the graph with ~30 SA legal priors from statute
  2. Runs trials: environment presents fact patterns, agent predicts outcomes
  3. Feedback loop updates edge confidences based on oracle (statute) verification
  4. Graph grows as new causal relationships are discovered
  5. Periodic accuracy reports show learning progress

Usage:
  python3 main.py                  # Run 500 trials, resume from legal_graph.db
  python3 main.py --fresh          # Start from a clean graph
  python3 main.py --trials 2000    # Run 2000 trials
  python3 main.py --query          # Interactive plain-language query mode
  python3 main.py --parse-statutes # Run AustLII parser on sample statute texts
"""

import argparse
import os
import sys

from causal_graph import LegalCausalGraph
from legal_environment import LegalEnvironment
from legal_agent import LegalAgent
from feedback_loop import LegalFeedbackLoop
from seed import seed_legal_priors


def run_training(
    db_path: str = "legal_graph.db",
    max_trials: int = 500,
    fresh: bool = False,
    verbose: bool = True,
) -> LegalCausalGraph:
    """Run the CGLA-Legal training loop."""

    if fresh and os.path.exists(db_path):
        os.remove(db_path)
        wal = db_path + "-wal"
        shm = db_path + "-shm"
        for f in (wal, shm):
            if os.path.exists(f):
                os.remove(f)
        print(f"[main] Cleared existing graph: {db_path}")

    print("=" * 65)
    print("CGLA-Legal — Causal Graph Learning Agent: SA Legal Domain")
    print("=" * 65)

    cg = LegalCausalGraph(db_path=db_path)
    env = LegalEnvironment(shuffle=True)
    agent = LegalAgent(cg, epsilon=0.15)
    loop = LegalFeedbackLoop(env, cg, agent)

    # Seed with SA legal priors
    priors = seed_legal_priors()
    cg.seed(priors)
    print(f"Seeded graph with {len(priors)} SA legal priors.")
    print(f"Graph: {cg.edge_count} edges, {cg.node_count} nodes\n")

    print(f"Starting {max_trials} trial learning loop...")
    print("-" * 65)

    report_interval = max(1, max_trials // 10)

    for i in range(max_trials):
        record = loop.run_single_trial()

        if verbose and (i + 1) % report_interval == 0:
            acc = loop.accuracy()
            acc_recent = loop.accuracy_last_n(50)
            total_edges = cg.edge_count
            seeded = sum(1 for e in cg.get_all_edges() if e.get("provenance") == "prior_knowledge")
            verified = sum(1 for e in cg.get_all_edges() if e.get("provenance") == "trial_verified")
            parsed = sum(1 for e in cg.get_all_edges() if e.get("provenance") == "statute_parsed")

            print(f"[Trial {i+1:>4}] "
                  f"Accuracy: {acc:.1%} overall | {acc_recent:.1%} last 50 | "
                  f"Edges: {total_edges} ({seeded} seeded, {verified} verified, {parsed} parsed)")

    print("\n" + "=" * 65)
    print("TRAINING COMPLETE")
    print("=" * 65)
    print(f"Total trials:  {loop.trial_count}")
    print(f"Final accuracy: {loop.accuracy():.1%}")
    print(f"Total edges:   {cg.edge_count}")

    all_edges = cg.get_all_edges()
    by_provenance = {}
    for e in all_edges:
        p = e.get("provenance", "unknown")
        by_provenance[p] = by_provenance.get(p, 0) + 1
    for prov, count in sorted(by_provenance.items()):
        print(f"  {prov}: {count}")

    print("\nAccuracy by area:")
    for area, acc in env.accuracy_by_area().items():
        print(f"  {area}: {acc:.1%}")

    # Show highest-confidence edges discovered
    high_conf = sorted(
        [e for e in all_edges if e.get("provenance") == "trial_verified"],
        key=lambda e: e.get("confidence", 0.0),
        reverse=True,
    )[:10]
    if high_conf:
        print("\nTop trial-verified edges (highest confidence):")
        for e in high_conf:
            print(f"  {e['cause']} → {e['effect']} "
                  f"[{e.get('jurisdiction', '?')}] "
                  f"conf={e.get('confidence', 0):.2f} "
                  f"trials={e.get('trial_count', 0)}")

    return cg


def run_statute_parser(cg: LegalCausalGraph) -> None:
    """Run the AustLII parser on sample statute texts and merge into graph."""
    from austlii_parser import parse_statute_batch, SAMPLE_STATUTE_TEXTS

    print("\n[Parser] Extracting edges from statute texts via Qwen...")
    edges = parse_statute_batch(SAMPLE_STATUTE_TEXTS)

    if not edges:
        print("[Parser] No edges extracted. Is Ollama running with qwen2.5:7b?")
        return

    print(f"[Parser] Extracted {len(edges)} edges. Merging into graph...")
    cg.seed(edges)
    print(f"[Parser] Graph now has {cg.edge_count} edges.")


def main() -> None:
    parser = argparse.ArgumentParser(description="CGLA-Legal training and query")
    parser.add_argument("--db", default="legal_graph.db", help="SQLite database path")
    parser.add_argument("--trials", type=int, default=500, help="Number of training trials")
    parser.add_argument("--fresh", action="store_true", help="Start from a clean graph")
    parser.add_argument("--query", action="store_true", help="Interactive plain-language query mode")
    parser.add_argument("--parse-statutes", action="store_true",
                        help="Run AustLII parser on sample statute texts")
    parser.add_argument("--model", default="qwen2.5:7b", help="Ollama model for NL parsing")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-trial output")
    args = parser.parse_args()

    cg = run_training(
        db_path=args.db,
        max_trials=0 if args.query else args.trials,
        fresh=args.fresh,
        verbose=not args.quiet,
    )

    if args.parse_statutes:
        run_statute_parser(cg)

    if args.query:
        from query import interactive_query_loop
        # Load existing graph without running trials
        if not (args.query and args.trials == 0):
            cg = LegalCausalGraph(db_path=args.db)
        interactive_query_loop(cg, model=args.model)


if __name__ == "__main__":
    main()
