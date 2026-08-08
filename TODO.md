# This session

Ranked by what matters, not by what's interesting. Source: bond-threshold and
fences bugs proven wrong against statute in au-legal-benchmark; website claim
checked against the neutral-judge results in that repo; hybrid-graph verdict
from hybrid_graph_test.py run against a COPY of legal_graph.db.

- [x] **1. Bond threshold — ALREADY CORRECT, not a bug.** Tested directly:
      the tiered s61(3)(a)/(b) conjunction gates already exist in seed.py with
      the $800/wk prescribed-rate split, and `_keyword_facts` already extracts
      the tier + rate comparison. H001 ($950/wk, $5,000 bond) correctly
      resolves `bond_amount_valid`; H012 (bond increase to $2,600 on $700/wk)
      correctly resolves `bond_amount_valid`; SA_T002 ($450/wk, $2,500 bond)
      correctly resolves `bond_amount_invalid`. My prediction that this would
      fail was wrong — verified end-to-end before touching anything.
- [x] **2. Fenced dividing fences.** Found ~30 fence edges + tiered bond
      logic already sitting uncommitted from earlier in this session (842
      lines across 9 files) — verified with pytest (13/13) + graph_lint (0
      errors) and committed (ca624b0). Found and fixed one real retrieval gap
      while verifying: `neighbour_refuses_to_contribute_to_dividing_fence`'s
      description only covered "neighbour won't pay", not "neighbour built it
      and is billing me" — same legal question, asymmetric wording caused a
      conservative model to select nothing. Broadened the description
      (checked against test_no_benchmark_leakage.py first). H004 and H001/H012
      from au-legal-benchmark now verified resolving correctly end-to-end.
- [x] **3. /data page claim — already correct, already live** (commit
      302493f, no uncommitted changes). Checked app.py's BENCHMARK dict and
      templates/data.html directly: it already states "Sonnet is slightly
      ahead on the questions both systems cover (40/46 vs 38/46)" and frames
      the overall 45/53-vs-40/53 win explicitly as coming from declining 7
      out-of-scope questions Sonnet answered "confidently and wrongly" — not
      as a legal-knowledge claim. Grepped every other template + app.py for
      Sonnet/beat/outperform: no other page makes a comparative claim. My
      earlier recommendation to fix this was based on a stale read; the site
      was already fixed.
- [ ] **4. Build DVC-detection hybrid graph — narrow scope only.**
      hybrid_graph_test.py showed AUC 0.844 for unmodelled-topic detection but
      0.536 (no signal) for other-state/jurisdiction. Wire node embeddings +
      nearest-node similarity ONLY into a query-logging path that flags
      low-similarity in-scope-looking queries as coverage gaps. Do NOT touch
      out-of-scope / jurisdiction detection with this — proven to make it
      worse. Do NOT let embedding similarity substitute for a real edge in
      traversal.
- [~] **5. Coverage expansion — started, blocked by a real discovery.**
      Went to build intestacy-tier + Wills-formality edges against
      Administration and Probate Act 1919 (SA) s72G / Wills Act 1936 (SA)
      ss8/20/20A, per the plan. Found first: seed.py ALREADY has time-bounded
      intestacy edges citing "Succession Act 2023 (SA) ss.105-108... $120,000"
      from 2025-01-01 — because both source Acts were repealed 1 Jan 2025.
      Fetched Succession Act 2023 (SA) via Zero, confirmed against its actual
      text, and corrected 6 already-published au-legal-benchmark questions
      (H013 had wrong DOLLAR FIGURES, not just a stale cite — preferential
      legacy $100k -> $120k). Tested the graph against the corrected
      questions directly: it currently returns only the generic
      `estate_distributed_by_intestacy` terminal, not the specific
      spouse/child split — confirms the distribution FORMULA (Succession Act
      2023 s105: preferential legacy + half-of-balance tiers) is the real,
      still-open coverage gap. That is the concrete next target, now backed
      by current-law sources/succession_act_2023_sa.txt (already fetched,
      already in the legislation archive). DVC-signal-driven prioritisation
      (rather than this manual pick) is still future work — the detector
      needs live traffic through it first.

## Notes while working

- Always `rm legal_graph.db` after any seed.py change before re-running
  benchmarks — stale DB silently keeps old edges (per CLAUDE.md).
- Every new/changed edge needs a statute citation; mark `verified` only after
  reading the cited provision (already have s61/reg8/s8(7) quotes verified in
  au-legal-benchmark/ground_truth/verified.json — reuse them, don't re-derive).
- Watch for keyword overlap with existing domains per CLAUDE.md guidance.
