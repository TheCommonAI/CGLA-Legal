"""CGLA-Legal — interactive terminal query CLI.

Ask plain-language legal questions against the causal graph from the terminal.
The original RL training loop this file used to host now lives in research/.

Usage:
  python3 main.py                # interactive query mode
  python3 main.py --query       # same (kept for compatibility)
  python3 main.py --fresh       # re-seed the graph from seed.py first
"""

import argparse
import os

from causal_graph import LegalCausalGraph
from seed import seed_legal_priors
from query import interactive_query_loop


def main() -> None:
    parser = argparse.ArgumentParser(description="CGLA-Legal interactive query CLI")
    parser.add_argument("--db", default="legal_graph.db", help="SQLite database path")
    parser.add_argument("--query", action="store_true", help="(default) interactive query mode")
    parser.add_argument("--fresh", action="store_true", help="Delete the DB and re-seed from seed.py")
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", "qwen2.5-coder:7b"),
                        help="LLM model for fact extraction / explanation")
    args = parser.parse_args()

    if args.fresh and os.path.exists(args.db):
        os.remove(args.db)
        for suffix in ("-wal", "-shm"):
            p = args.db + suffix
            if os.path.exists(p):
                os.remove(p)
        print(f"[main] Cleared existing graph: {args.db}")

    cg = LegalCausalGraph(db_path=args.db)
    if cg.edge_count == 0:
        priors = seed_legal_priors()
        cg.seed(priors)
        print(f"[main] Seeded graph with {len(priors)} legal priors.")
    print(f"[main] Graph: {cg.edge_count} edges, {cg.node_count} nodes")

    interactive_query_loop(cg, model=args.model)


if __name__ == "__main__":
    main()
