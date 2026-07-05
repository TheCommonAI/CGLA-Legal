# Research prototypes (not used in production)

These scripts are the original CGLA research stack — the RL training loop
(`legal_environment.py`, `legal_agent.py`, `feedback_loop.py`), statute parsing
experiments (`austlii_parser.py`, `expand.py`, `batch_expand.py`, `backfill.py`),
and evaluation harnesses (`ablation.py`, `legalbench_runner.py`, `train.py`,
`verify.py`).

The production app (`app.py` / `query.py` / `causal_graph.py` / `seed.py` /
`classifier.py` / `user_feedback.py`) does not import anything from this
directory. Kept for the research paper; run them from inside this directory.
