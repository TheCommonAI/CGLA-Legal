"""Guard against training on the test set.

FactLibrary example phrasings are embedded and used for retrieval. If a question
from paraphrase_benchmark.json is pasted in as an example, that question is
guaranteed to retrieve its own fact and the benchmark stops measuring
generalisation — it measures whether we copied the answer key.

This is not hypothetical: the first version of the 2026-07 description block
copied 15 benchmark questions verbatim and produced a fake 100%.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fact_library import FACT_DESCRIPTIONS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _normalise(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _load_benchmark_questions(name: str):
    path = os.path.join(ROOT, name)
    if not os.path.exists(path):
        return []
    raw = re.sub(r"\s*//[^\n]*", "", open(path).read())
    # scenario_benchmark.json calls the field fact_pattern; it is the same hazard.
    return [_normalise(x.get("question") or x.get("fact_pattern") or "")
            for x in json.loads(raw)]


def _all_benchmark_questions():
    qs = []
    for f in ("paraphrase_benchmark.json", "benchmark.json", "scenario_benchmark.json",
              # Published comparison suites. These are the ones outside models are
              # ranked on, so a leak here is not just a fake score for us — it is
              # a rigged public benchmark.
              "sa_law_benchmark.json", "australian_law_benchmark.json"):
        qs.extend(_load_benchmark_questions(f))
    return [q for q in qs if q]


def test_no_example_is_a_benchmark_question():
    """No FactLibrary example may reproduce a benchmark question."""
    bench = _all_benchmark_questions()
    assert bench, "no benchmark questions loaded — the guard would pass vacuously"

    leaks = []
    for fact, entry in FACT_DESCRIPTIONS.items():
        for eg in entry.get("eg", []):
            ne = _normalise(eg)
            if not ne:
                continue
            for bq in bench:
                # Exact match, or one contains the other at very similar length —
                # catches trivial edits like adding "for that" to the end.
                if ne == bq or ((ne in bq or bq in ne) and abs(len(ne) - len(bq)) < 14):
                    leaks.append((fact, eg))
                    break

    assert not leaks, (
        "FactLibrary examples reproduce benchmark questions — the benchmark would "
        "be measuring memorisation, not generalisation:\n"
        + "\n".join(f"  {f}: {e!r}" for f, e in leaks)
    )


def test_descriptions_are_not_just_the_node_name():
    """A curated entry must add information beyond the un-snake-cased node name."""
    empty = [
        f for f, entry in FACT_DESCRIPTIONS.items()
        if _normalise(str(entry.get("desc", ""))) == _normalise(f.replace("_", " "))
    ]
    assert not empty, f"descriptions add nothing over the node name: {empty}"
