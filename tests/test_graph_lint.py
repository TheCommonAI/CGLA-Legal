"""Pytest suite for CGLA-Legal.

Run with:
    python3 -m pytest tests/
"""

import os
import sys
import tempfile

import pytest

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from causal_graph import LegalCausalGraph
from graph_lint import lint_graph
from seed import seed_legal_priors


def test_seeded_graph_has_no_lint_errors():
    """Re-seeding from seed.py must not produce graph-lint errors.

    Warnings are allowed (some intermediate facts intentionally do not reach a
    terminal outcome by themselves), but any error indicates a structural bug
    in the graph that will cause silent outside_scope failures.
    """
    db = tempfile.mktemp(suffix=".db")
    cg = LegalCausalGraph(db_path=db)
    cg.seed(seed_legal_priors())
    issues = lint_graph(cg)
    errors = [i for i in issues if i["severity"] == "error"]
    assert not errors, "graph lint errors found:\n" + "\n".join(
        f"  {e['type']}: {e.get('node') or e.get('edge') or e.get('gate')}"
        for e in errors
    )


def test_no_fully_isolated_nodes_after_seed():
    """Every node in the seeded graph should participate in at least one edge."""
    db = tempfile.mktemp(suffix=".db")
    cg = LegalCausalGraph(db_path=db)
    cg.seed(seed_legal_priors())
    isolated = [n for n in cg.graph.nodes() if cg.graph.degree(n) == 0]
    assert not isolated, f"fully isolated nodes found: {isolated}"


def test_terminal_nodes_are_not_used_as_intermediates():
    """A node with a terminal suffix should never appear as a cause."""
    db = tempfile.mktemp(suffix=".db")
    cg = LegalCausalGraph(db_path=db)
    cg.seed(seed_legal_priors())
    bad = [
        n for n in cg.graph.nodes()
        if cg._is_terminal_outcome(n) and cg.graph.out_degree(n) > 0
    ]
    assert not bad, f"terminal nodes used as causes: {bad}"
