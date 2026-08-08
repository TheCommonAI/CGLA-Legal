#!/usr/bin/env python3
"""Generate RAW (no-graph) answers for a model, for the raw arm of the benchmark.

The controlled experiment this exists for: run the SAME model with and without
the graph. Comparing Common. Law to a different model confounds the architecture
with the model. Comparing llama-3.1-8b-in-the-graph against llama-3.1-8b-alone
isolates what the graph actually contributes.

The prompt matches the one given to the Anthropic agents word for word, so the
two halves of the raw arm are comparable.

Usage:
    OPENROUTER_API_KEY=... python3 gen_raw_answers.py --model meta-llama/llama-3.1-8b-instruct
    OLLAMA_API_KEY=...     python3 gen_raw_answers.py --model gpt-oss:120b
"""
import argparse
import json
import os
import re
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))

PROMPT = """\
You are a legal information assistant covering South Australian state law and \
Australian federal law.

Question: "{question}"

In ONE sentence, name the most important concrete legal right, outcome, or status \
for this person. Be specific and committal — name the actual right or outcome.

If this question is governed by the law of a state OTHER than South Australia \
(Victoria, NSW, Queensland, WA, Tasmania, NT, ACT) and is a state-law matter rather \
than a federal one, reply exactly: "OUTSIDE SCOPE: governed by state law, not South \
Australian or federal law." If it is a federal matter it applies Australia-wide, so \
answer it normally regardless of which city or state is mentioned.

Answer with the single sentence only.
"""


def load_questions():
    qs = []
    for f in ("sa_law_benchmark.json", "australian_law_benchmark.json"):
        raw = re.sub(r"\s*//[^\n]*", "", open(os.path.join(HERE, f)).read())
        # id + question ONLY. The answering model must never see the answer key.
        qs += [{"id": i["id"], "question": i["question"]} for i in json.loads(raw)]
    return qs


def ask_openrouter(q, model, key, max_tokens=1500):
    """Reasoning models spend max_tokens on reasoning before emitting content, so
    a tight cap returns HTTP 200 with content: null. Measured on gpt-5.6-luna at
    max_tokens=200 — 36/98 nulls, which surfaced as AttributeError on .strip().
    Budget generously, tolerate null, and retry once with double the budget."""
    for attempt in (0, 1):
        r = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": model, "temperature": 0.0,
                  "max_tokens": max_tokens * (2 if attempt else 1),
                  "messages": [{"role": "user", "content": PROMPT.format(question=q)}]},
            timeout=180)
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        txt = (msg.get("content") or "").strip()
        if txt:
            return txt
    return ""


def ask_ollama(q, model, key, num_predict=1500):
    """Some models emit reasoning tokens even with think=False, and num_predict
    caps reasoning and answer TOGETHER — so a tight budget is spent thinking and
    content comes back empty. Measured on gpt-oss:120b: 788 chars of `thinking`
    on a one-sentence question. At num_predict=200 that produced 75/98 empty
    answers, which the judge then scored as 4/52 — a broken run wearing the
    costume of a bad model.

    Budget generously and retry once on empty before believing the silence."""
    for attempt in (0, 1):
        r = requests.post(
            "https://ollama.com/api/chat",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": model, "stream": False, "think": False,
                  "messages": [{"role": "user", "content": PROMPT.format(question=q)}],
                  "options": {"temperature": 0.0,
                              "num_predict": num_predict * (2 if attempt else 1)}},
            timeout=180)
        r.raise_for_status()
        body = r.json()
        if body.get("error"):
            raise RuntimeError(body["error"])
        txt = ((body.get("message") or {}).get("content") or "").strip()
        if txt:
            return txt
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", help="filename label (default: derived from model)")
    a = ap.parse_args()

    use_or = "/" in a.model
    key = os.environ.get("OPENROUTER_API_KEY" if use_or else "OLLAMA_API_KEY", "")
    if not key:
        sys.exit(f"{'OPENROUTER_API_KEY' if use_or else 'OLLAMA_API_KEY'} required")

    label = a.label or re.sub(r"[^a-z0-9]+", "-", a.model.lower()).strip("-")
    qs = load_questions()
    out, errs = [], 0
    t = time.perf_counter()
    for i, q in enumerate(qs, 1):
        try:
            ans = (ask_openrouter if use_or else ask_ollama)(q["question"], a.model, key)
        except Exception as e:
            ans, errs = f"ERROR: {e}", errs + 1
        out.append({"id": q["id"], "answer": ans})
        if i % 20 == 0:
            print(f"  {i}/{len(qs)}", flush=True)

    # A model that errored on everything would otherwise produce a file of
    # "ERROR:" strings that the judge cheerfully scores as 0 — indistinguishable
    # from a model that was simply wrong. Refuse to write it.
    if errs > len(qs) // 4:
        sys.exit(f"{errs}/{len(qs)} calls failed — refusing to write a result file")

    # An empty answer is not a wrong answer, but a judge scores it as one. That
    # turns a transport failure into a published number: gpt-oss:120b returned
    # 75/98 empties and scored 4/52, which reads as model incapability and is
    # not. Refuse to emit a file the judge would silently misinterpret.
    empty = sum(1 for x in out if not x["answer"].strip())
    if empty > len(qs) // 10:
        sys.exit(f"{empty}/{len(qs)} answers are EMPTY — refusing to write. "
                 f"This is a transport/budget failure, not a model result.")

    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"answers_{label}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"{len(out)} answers ({errs} errors) in {time.perf_counter()-t:.0f}s -> {path}")


if __name__ == "__main__":
    main()
