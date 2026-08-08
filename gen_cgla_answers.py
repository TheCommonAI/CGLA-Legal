#!/usr/bin/env python3
"""Produce Common. Law's own plain-English answers, for grading by the SAME judge
that grades the raw models.

Why this exists. The extractor arm scores a model on exact match against an
internal node name; the raw arm scores a sentence by LLM judge. Those are not
the same test — exact match is strictly harsher — so putting 83/98 next to a
judged raw score and calling it a comparison is invalid.

This runs the real product path and captures the sentence a user would actually
see, so Common. Law is graded on the same scale, by the same judge, as every
model it is being compared against.

For the controlled experiment, pass the SAME model used for the raw run:

    OPENROUTER_API_KEY=... python3 gen_cgla_answers.py \
        --model meta-llama/llama-3.1-8b-instruct --label cgla-llama-3.1-8b

That pairs with gen_raw_answers.py on the same model, and the difference
between the two is the graph's contribution with the model held constant.
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load_questions():
    qs = []
    for f in ("sa_law_benchmark.json", "australian_law_benchmark.json"):
        raw = re.sub(r"\s*//[^\n]*", "", open(os.path.join(HERE, f)).read())
        qs += [{"id": i["id"], "question": i["question"]} for i in json.loads(raw)]
    return qs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", required=True)
    a = ap.parse_args()

    os.environ["USE_ENTAILMENT"] = "1"
    os.environ.pop("KEYWORD_ONLY", None)

    from causal_graph import LegalCausalGraph
    from seed import seed_legal_priors
    from query import query_legal_graph

    cg = LegalCausalGraph(db_path=os.path.join(HERE, "legal_graph.db"))
    if cg.edge_count == 0:
        cg.seed(seed_legal_priors())
    try:
        from entailment import warm_corpus_cache
        warm_corpus_cache(cg)
    except Exception:
        pass

    qs = load_questions()
    out = []
    t = time.perf_counter()
    for i, q in enumerate(qs, 1):
        try:
            r = query_legal_graph(q["question"], cg, model=a.model)
            # explanation is either a plain string (the out-of-scope / SA-only
            # messages) or the 4-part dict {verdict, why, means, next_step}.
            #
            # Take `verdict` + `why`. `verdict` on its own is a bare "Yes"/"No" —
            # it is the headline of a 4-part UI, not an answer, and judging it
            # alone would fail Common. Law on nearly everything for reasons that
            # have nothing to do with legal correctness. `why` carries the actual
            # legal content, so the pair is the true analogue of the one committal
            # sentence the raw models were asked for.
            #
            # `means` and `next_step` are deliberately excluded: they are advice
            # about what to do next, which the raw models were never asked for.
            exp = r.get("explanation")
            if isinstance(exp, dict):
                ans = " ".join(x for x in ((exp.get("verdict") or "").strip(),
                                           (exp.get("why") or "").strip()) if x)
            else:
                ans = (exp or "").strip()
            ans = ans or f"[no explanation] {r.get('outcome')}"
        except Exception as e:
            ans = f"ERROR: {type(e).__name__}: {e}"
        out.append({"id": q["id"], "answer": ans, "outcome": (r or {}).get("outcome")
                    if isinstance(r, dict) else None})
        if i % 20 == 0:
            print(f"  {i}/{len(qs)}", flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"answers_{a.label}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"{len(out)} answers in {time.perf_counter()-t:.0f}s -> {path}")


if __name__ == "__main__":
    main()
