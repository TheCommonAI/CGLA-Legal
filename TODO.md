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
- [ ] **2. Fix dividing fences gap.** Fences Act 1975 (SA) s8(7): contribution
      to a dividing fence is half the MINIMUM cost of an adequate fence, in the
      absence of agreement. Graph currently returns outside_scope
      (SA_ND002 / au-legal-benchmark H004). Add keyword trigger + seed edges.
- [ ] **3. Correct the /data page claim.** Currently implies beating Claude
      Sonnet on legal ability. Under a neutral judge (mistral-large-3) on
      questions with a real answer, Sonnet is 50/52 and Common. Law v0.1 is
      45/52 (au-legal-benchmark README, "Results"). Reframe around the
      defensible claim: declines 40/46 out-of-jurisdiction questions where
      every raw model answers anyway.
- [ ] **4. Build DVC-detection hybrid graph — narrow scope only.**
      hybrid_graph_test.py showed AUC 0.844 for unmodelled-topic detection but
      0.536 (no signal) for other-state/jurisdiction. Wire node embeddings +
      nearest-node similarity ONLY into a query-logging path that flags
      low-similarity in-scope-looking queries as coverage gaps. Do NOT touch
      out-of-scope / jurisdiction detection with this — proven to make it
      worse. Do NOT let embedding similarity substitute for a real edge in
      traversal.
- [ ] **5. Coverage expansion using the DVC signal**, then the two
      already-ready areas: intestacy tiers (Administration and Probate Act
      s72G, six benchmark Qs already written: H013/H014/H016) and Wills Act
      formalities (s8, s20, s20A: H017/H018/H019).

## Notes while working

- Always `rm legal_graph.db` after any seed.py change before re-running
  benchmarks — stale DB silently keeps old edges (per CLAUDE.md).
- Every new/changed edge needs a statute citation; mark `verified` only after
  reading the cited provision (already have s61/reg8/s8(7) quotes verified in
  au-legal-benchmark/ground_truth/verified.json — reuse them, don't re-derive).
- Watch for keyword overlap with existing domains per CLAUDE.md guidance.
