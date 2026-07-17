"""Harvest the keyword pre-pass into training data for the entailment layer.

_keyword_facts() in query.py is not just brittle plumbing — it is a hand-built
dataset mapping ~2000 colloquial phrases to graph facts, accumulated over months of
real-world testing. This script mines that dataset so the entailment layer inherits
every phrase the keyword system ever learned.

For each `facts.append("X")` it walks up the enclosing `if any(w in tl for w in (...))`
guards and attributes those string literals to fact X. Output: fact_examples.json
  { "fact_name": ["phrase", "phrase", ...], ... }

These phrases become (a) retrieval anchors for embeddings and (b) a grounding
fallback in the entailment verifier: a fact whose harvested phrase appears in the
user's text is grounded in the user's own words, even if the LLM failed to quote it.

    python3 harvest_keyword_data.py          # writes fact_examples.json
    python3 harvest_keyword_data.py --stats  # summary only
"""

import argparse
import ast
import json
import os
from collections import defaultdict

QUERY_PATH = os.path.join(os.path.dirname(__file__), "query.py")
OUT_PATH = os.path.join(os.path.dirname(__file__), "fact_examples.json")


def _string_literals(node: ast.AST) -> list:
    """All string constants anywhere under an AST node."""
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            s = n.value.strip()
            # keep phrase-like literals; drop single chars and pure regex fragments
            if len(s) >= 3 and not s.startswith(("\\", "(?", "[")) and " " in s or (len(s) >= 4):
                if len(s) >= 3:
                    out.append(s)
    return out


class _Harvester(ast.NodeVisitor):
    """Walks _keyword_facts, tracking the string literals of enclosing `if` guards,
    and attributes them to each facts.append('X') found in that scope."""

    def __init__(self):
        self.fact_phrases = defaultdict(set)
        self._guard_stack = []  # list of sets of phrases from enclosing conditions

    def _current_guards(self):
        # Innermost non-empty guard only — the specific trigger for THIS append,
        # not the broad domain-level words that wrap the whole block (those would
        # attach "after he died" to every wills fact and blur retrieval).
        for g in reversed(self._guard_stack):
            if g:
                return set(g)
        return set()

    def visit_If(self, node: ast.If):
        guard = set(_string_literals(node.test))
        self._guard_stack.append(guard)
        for child in node.body:
            self.visit(child)
        self._guard_stack.pop()
        # else-branch: without the positive guard
        for child in node.orelse:
            self.visit(child)

    def visit_Call(self, node: ast.Call):
        # match facts.append("X")
        if (isinstance(node.func, ast.Attribute) and node.func.attr == "append"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "facts"
                and node.args and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)):
            fact = node.args[0].value
            phrases = self._current_guards()
            # keep phrases that look like natural language (have a space or are a word),
            # drop obvious regex/format noise
            for p in phrases:
                pl = p.lower().strip()
                if any(c in pl for c in ("\\", "{", "}", "|")) and " " not in pl:
                    continue
                self.fact_phrases[fact].add(pl)
        self.generic_visit(node)


def harvest() -> dict:
    tree = ast.parse(open(QUERY_PATH).read())
    # find _keyword_facts function
    fn = next((n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and n.name == "_keyword_facts"), None)
    if fn is None:
        raise SystemExit("could not find _keyword_facts in query.py")
    h = _Harvester()
    for stmt in fn.body:
        h.visit(stmt)
    # sort + cap per fact to keep the file lean and retrieval focused
    return {f: sorted(p)[:24] for f, p in sorted(h.fact_phrases.items()) if p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()
    data = harvest()
    total = sum(len(v) for v in data.values())
    print(f"harvested {total} phrases across {len(data)} facts")
    if args.stats:
        for f in sorted(data, key=lambda k: -len(data[k]))[:15]:
            print(f"  {len(data[f]):>3}  {f}")
        return
    json.dump(data, open(OUT_PATH, "w"), indent=1, ensure_ascii=False)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
