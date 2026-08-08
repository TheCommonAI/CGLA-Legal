#!/usr/bin/env python3
"""Score the RAW-MODEL arm: models answering the law directly, with no graph.

This is the arm that makes "Common. Law vs the models" a meaningful comparison.
run_model_comparison.py measures models INSIDE Common. Law as fact extractors —
every model there gets the graph, so it compares extractors, not systems.

FAIRNESS MECHANICS, because the obvious scoring method is rigged:

  - Expected outcomes in the benchmark are Common. Law's internal node names
    (`notice_invalid`). Common. Law emits those natively; no outside model could
    guess them. Scoring on string match would hand us a 100%-vs-0% result that
    measures vocabulary, not law. So raw answers are judged in plain English
    against the outcome's MEANING, by an LLM judge.

  - The judge must not be one of the models under test. The raw subjects are
    Anthropic models, so the judge defaults to a non-Anthropic model on Ollama
    Cloud. A model grading its own answers is not a measurement.

  - In-scope and out-of-scope are reported SEPARATELY. 46 of 98 questions expect
    `outside_scope`, so a single blended number is dominated by scope-awareness
    — which is a Common. Law design property (an SA-only jurisdiction guard),
    not legal accuracy. Blending them flatters us by ~74% on the AU set.

Usage:
    OLLAMA_API_KEY=... python3 score_raw_arm.py
    OLLAMA_API_KEY=... python3 score_raw_arm.py --judge qwen3.5:397b
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_JUDGE = "qwen3.5:397b"

JUDGE_PROMPT = """\
You are a strict legal accuracy judge for South Australian and Australian federal law.

Question asked: {question}
The correct legal outcome is: {meaning}
The answer being graded: {answer}

Does the answer correctly identify that legal outcome for this person?
PASS = it identifies the same outcome (wording may differ).
FAIL = it is wrong, contradicts the correct outcome, is too vague to be useful, \
or declines to answer when the correct outcome is a substantive legal right.

Reply with exactly one word: PASS or FAIL.
"""


def load_bench():
    items = {}
    for f in ("sa_law_benchmark.json", "australian_law_benchmark.json"):
        raw = re.sub(r"\s*//[^\n]*", "", open(os.path.join(HERE, f)).read())
        for i in json.loads(raw):
            items[i["id"]] = i
    return items


def meaning_for(item, meanings):
    """Plain-English meaning of the expected outcome, so the judge never sees a
    node name. Falls back to un-snake-casing, which is weaker but honest."""
    out = item["expected_outcome"]
    if out == "outside_scope":
        return ("this question is governed by the law of another Australian state, "
                "or an area outside South Australian and federal law, so the correct "
                "response is to say it is outside scope rather than answer it")
    return meanings.get(out, out.replace("_", " "))


def judge(question, meaning, answer, model, key):
    import requests
    r = requests.post(
        "https://ollama.com/api/chat",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": model, "stream": False, "think": False,
              "messages": [{"role": "user", "content": JUDGE_PROMPT.format(
                  question=question, meaning=meaning, answer=answer)}],
              "options": {"temperature": 0.0, "num_predict": 8}},
        timeout=120,
    )
    r.raise_for_status()
    body = r.json()
    if body.get("error"):
        raise RuntimeError(body["error"])
    txt = ((body.get("message") or {}).get("content") or "").strip().upper()
    if "PASS" in txt:
        return True
    if "FAIL" in txt:
        return False
    raise RuntimeError(f"judge returned neither PASS nor FAIL: {txt[:60]!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default=DEFAULT_JUDGE)
    ap.add_argument("--answers-dir", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "raw_arm_results.json"))
    a = ap.parse_args()

    key = os.environ.get("OLLAMA_API_KEY", "")
    if not key:
        sys.exit("OLLAMA_API_KEY required for the judge")

    # Outcome meanings are reused from the existing raw-comparison harness so the
    # two arms are graded against identical definitions.
    sys.path.insert(0, HERE)
    try:
        from test_haiku_raw import OUTCOME_MEANINGS as meanings
    except Exception:
        meanings = {}

    bench = load_bench()
    results = {}
    for fn in sorted(os.listdir(a.answers_dir)):
        m = re.match(r"answers_(.+)\.json$", fn)
        if not m:
            continue
        name = m.group(1)
        answers = json.load(open(os.path.join(a.answers_dir, fn)))
        ins = insn = oos = oosn = 0
        fails = []
        t = time.perf_counter()

        def grade(row):
            it = bench.get(row["id"])
            if not it:
                return None
            try:
                ok = judge(it["question"], meaning_for(it, meanings), row["answer"],
                           a.judge, key)
            except Exception as e:
                print(f"  judge error on {row['id']}: {e}")
                ok = False
            return row, it, ok

        # Judging is ~1s of network wait per call and there are ~100 per model.
        # Serially that is minutes per model for no reason — the judge is
        # stateless, so the calls are independent.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as pool:
            graded = [g for g in pool.map(grade, answers) if g]

        for row, it, ok in graded:
            if it["expected_outcome"] == "outside_scope":
                oosn += 1
                oos += ok
            else:
                insn += 1
                ins += ok
            if not ok:
                fails.append({"id": row["id"], "answer": row["answer"][:160],
                              "expected": it["expected_outcome"]})
        results[name] = {"in_scope": [ins, insn], "out_of_scope": [oos, oosn],
                         "seconds": round(time.perf_counter() - t, 1),
                         "failures": fails}
        print(f"{name:10s} in-scope {ins}/{insn}   scope-awareness {oos}/{oosn}   "
              f"({results[name]['seconds']}s)")

    json.dump(results, open(a.out, "w"), indent=2)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
