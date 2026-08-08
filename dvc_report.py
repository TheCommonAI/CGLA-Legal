#!/usr/bin/env python3
"""Summarise dvc_log.jsonl: cluster genuine no-match queries by nearest node
to surface where the graph most needs extending next.

This is the demand-driven counterpart to guessing at coverage gaps — the log
only grows from real, uncached questions that made it through the keyword
pre-pass, the uncovered-area gate, AND entailment/classifier extraction
without matching a single fact. Every row here is a request the graph
genuinely could not help with.

Usage:
    python3 dvc_report.py                  # cluster by nearest node
    python3 dvc_report.py --min-sim 0.5    # only "close misses" (near-hits with
                                            #  no matching edge — cheapest to fix)
"""
import argparse
import json
import os
from collections import Counter, defaultdict

LOG = os.environ.get(
    "DVC_LOG_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "dvc_log.jsonl"),
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-sim", type=float, default=0.0)
    ap.add_argument("--max-sim", type=float, default=1.0)
    a = ap.parse_args()

    if not os.path.exists(LOG):
        print(f"no log at {LOG} yet — nothing has hit the genuine no-match path")
        return

    rows = [json.loads(l) for l in open(LOG) if l.strip()]
    rows = [r for r in rows if a.min_sim <= r["similarity"] <= a.max_sim]
    print(f"{len(rows)} coverage-gap events in range [{a.min_sim}, {a.max_sim}]")
    if not rows:
        return

    by_node = defaultdict(list)
    for r in rows:
        by_node[r["nearest_node"]].append(r)

    print("\nclustered by nearest existing node (candidate area to extend):\n")
    for node, group in sorted(by_node.items(), key=lambda kv: -len(kv[1])):
        sims = [g["similarity"] for g in group]
        print(f"  {len(group):3d}x  near '{node}'  (sim {min(sims):.2f}-{max(sims):.2f})")
        for g in sorted(group, key=lambda g: -g["similarity"])[:3]:
            print(f"         {g['similarity']:.2f}  {g['question'][:70]}")

    print(f"\ntotal distinct nearby nodes: {len(by_node)}")
    print("Highest-volume clusters with HIGH similarity (>0.5) are the cheapest fix — "
          "the graph is one edge away, not a whole new area.")


if __name__ == "__main__":
    main()
