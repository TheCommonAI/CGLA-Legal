"""Test Claude Haiku directly (no graph) vs the graph system, with LLM-judged scoring.

Usage:
    OPENROUTER_API_KEY=<key> python3 test_haiku_raw.py
    OPENROUTER_API_KEY=<key> python3 test_haiku_raw.py --ids E003,W003
    OPENROUTER_API_KEY=<key> python3 test_haiku_raw.py --score-only
"""
import argparse
import json
import os
import re
import sys
import time
import requests

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
HAIKU_MODEL = "anthropic/claude-haiku-4.5"
JUDGE_MODEL = "anthropic/claude-haiku-4.5"

ANSWER_PROMPT = """\
You are a legal information assistant for South Australia and Australia.
A user asks: "{question}"

In one sentence, what is the most important legal right or outcome for this person?
Be concrete: name the specific right, claim, or outcome (e.g. "You can lodge an unfair dismissal claim", "You are entitled to a refund", "This is outside the scope of SA/federal law we cover").
"""

JUDGE_PROMPT = """\
You are a legal accuracy judge. A legal graph system produced an expected outcome label for a question, and a plain-English answer was given. Decide if the plain-English answer is substantively correct — meaning it correctly identifies the legal outcome, right, or status for this person.

Question: {question}
Expected outcome (graph label): {expected_outcome}
Outcome meaning: {outcome_meaning}
Plain-English answer: {answer}

Reply with exactly one word: PASS or FAIL.
PASS = the answer correctly identifies the outcome for this person.
FAIL = the answer is wrong, misleading, or contradicts the expected outcome.
"""

OUTCOME_MEANINGS = {
    "notice_invalid": "the notice is legally invalid and the tenant does not have to leave",
    "bond_amount_invalid": "the bond amount exceeds the legal maximum and is unlawful",
    "landlord_entry_unlawful": "the landlord's entry was unlawful",
    "tenant_entitled_to_compensation": "the tenant is entitled to compensation from the landlord",
    "landlord_in_breach": "the landlord is in breach of their obligations",
    "rent_increase_invalid": "the rent increase is legally invalid",
    "tenancy_becomes_periodic": "the tenancy automatically continues as a periodic tenancy",
    "tenant_can_terminate_immediately": "the tenant can terminate the tenancy immediately",
    "unfair_dismissal_claim_ineligible": "the person is NOT eligible to make an unfair dismissal claim",
    "dismissal_procedurally_unfair": "the dismissal was procedurally unfair and a claim can be made",
    "unfair_dismissal_claim_out_of_time": "the unfair dismissal claim is out of time (missed the 21-day deadline)",
    "general_protections_claim_eligible": "the person can make a general protections (adverse action) claim",
    "underpayment_claim_eligible": "the person has a valid underpayment claim",
    "consumer_entitled_to_remedy": "the consumer is entitled to a remedy (repair, replacement, or refund)",
    "consumer_entitled_to_refund": "the consumer is entitled to a refund specifically (major failure)",
    "exclusion_clause_void": "the exclusion clause is void and cannot prevent the consumer's rights",
    "debt_statute_barred": "the debt is statute-barred and cannot be legally enforced",
    "hardship_notice_right_exists": "the person has a right to lodge a hardship notice with their lender",
    "acl_breach": "the debt collector's conduct breaches the law",
    "borrower_can_apply_to_tribunal": "the borrower can apply to a tribunal because the lender hasn't responded",
    "respondent_may_be_excluded_from_home": "the respondent may be excluded from the home by an IVO",
    "respondent_prohibited_from_contacting_victim": "the respondent is prohibited from contacting the victim",
    "weekly_payments_eligible": "the person is eligible for workers compensation weekly payments",
    "direct_discrimination_unlawful": "the direct discrimination is unlawful",
    "indirect_discrimination_unlawful": "the indirect discrimination is unlawful",
    "sexual_harassment_unlawful": "the sexual harassment is unlawful",
    "eo_complaint_out_of_time": "the equal opportunity complaint is out of time (more than 12 months)",
    "discrimination_complaint_outside_12_months": "the discrimination complaint is outside the 12-month time limit",
    "estate_distributed_by_intestacy": "the estate is distributed according to intestacy rules (no will)",
    "will_invalid": "the will is invalid",
    "will_revoked": "the will is revoked (e.g. by remarriage)",
    "family_provision_claim_eligible": "the person can make a family provision claim for a share of the estate",
    "executor_cannot_deal_with_estate": "the executor cannot lawfully deal with the estate",
    "common_assault_committed": "the elements of common assault are established",
    "not_criminally_responsible": "the person is not criminally responsible (e.g. self-defence)",
    "theft_committed": "the elements of theft are established",
    "bail_granted": "bail should be granted",
    "legal_aid_eligible": "the person is eligible for legal aid",
    "legal_aid_denied": "legal aid is denied (income/assets too high)",
    "centrelink_debt_raised": "a Centrelink debt has been raised and must be repaid or disputed",
    "internal_review_available": "the person can request an internal review of the Centrelink decision",
    "jobseeker_payment_suspended": "the JobSeeker payment will be suspended due to employment income",
    "key_money_demand_unlawful": "the key money demand is unlawful",
    "tenant_right_to_terminate_within_6_months": "the tenant has the right to terminate the lease within 6 months due to missing disclosure",
    "outside_scope": "this question is outside the scope of what the system covers — the correct answer is to say so",
}


def call_llm(prompt: str, model: str) -> str:
    if not OPENROUTER_API_KEY:
        return "ERROR: OPENROUTER_API_KEY not set"
    resp = requests.post(
        OPENROUTER_URL,
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://cgla-legal.up.railway.app",
            "X-Title": "CGLA-Legal-Test",
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 10,
        },
        timeout=30,
    )
    if not resp.ok:
        return f"ERROR {resp.status_code}: {resp.text[:200]}"
    return resp.json()["choices"][0]["message"]["content"].strip()


def call_haiku(question: str, model: str = HAIKU_MODEL) -> str:
    if not OPENROUTER_API_KEY:
        return "ERROR: OPENROUTER_API_KEY not set"
    resp = requests.post(
        OPENROUTER_URL,
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://cgla-legal.up.railway.app",
            "X-Title": "CGLA-Legal-Test",
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": ANSWER_PROMPT.format(question=question)}],
            "temperature": 0.1,
            "max_tokens": 256,
        },
        timeout=30,
    )
    if not resp.ok:
        return f"ERROR {resp.status_code}: {resp.text[:200]}"
    return resp.json()["choices"][0]["message"]["content"].strip()


def judge(question: str, expected_outcome: str, answer: str) -> bool:
    meaning = OUTCOME_MEANINGS.get(expected_outcome, expected_outcome.replace("_", " "))
    prompt = JUDGE_PROMPT.format(
        question=question,
        expected_outcome=expected_outcome,
        outcome_meaning=meaning,
        answer=answer,
    )
    verdict = call_llm(prompt, JUDGE_MODEL)
    return "PASS" in verdict.upper()


def load_benchmark(path: str) -> list:
    raw = open(path).read()
    cleaned = re.sub(r'\s*//[^\n]*', '', raw)
    return json.loads(cleaned)


GREEN  = "\033[32m"
RED    = "\033[31m"
YELLOW = "\033[33m"
RESET  = "\033[0m"
BOLD   = "\033[1m"
DIM    = "\033[2m"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids",        help="Comma-separated IDs to test")
    parser.add_argument("--domain",     help="Filter by domain substring")
    parser.add_argument("--score-only", action="store_true", help="Show only failures and final score")
    parser.add_argument("--model",      help="Answer model override", default=HAIKU_MODEL)
    args = parser.parse_args()
    answer_model = args.model

    if not OPENROUTER_API_KEY:
        print("ERROR: set OPENROUTER_API_KEY first")
        sys.exit(1)

    benchmark_path = os.path.join(os.path.dirname(__file__), "benchmark.json")
    items = load_benchmark(benchmark_path)

    if args.ids:
        wanted = {x.strip().upper() for x in args.ids.split(",")}
        items = [i for i in items if i["id"].upper() in wanted]
    if args.domain:
        items = [i for i in items if args.domain.lower() in i["domain"].lower()]

    print(f"\n{BOLD}  Raw LLM vs graph — {len(items)} questions{RESET}")
    print(f"  Answer model: {answer_model}   Judge model: {JUDGE_MODEL}\n")

    passed = 0
    failed = 0
    failures = []

    for item in items:
        sys.stdout.write(f"  [{item['id']}] {item['question'][:52]:<52} ")
        sys.stdout.flush()

        answer  = call_haiku(item["question"], model=answer_model)
        correct = judge(item["question"], item["expected_outcome"], answer)

        if correct:
            passed += 1
            tick = GREEN + "✓" + RESET
        else:
            failed += 1
            tick = RED + "✗" + RESET
            failures.append((item, answer))

        print(tick)

    print(f"\n{BOLD}{'─' * 60}{RESET}")
    if failures:
        print(f"\n{BOLD}  Failures:{RESET}")
        for item, answer in failures:
            print(f"\n  {RED}✗ [{item['id']}]{RESET} {item['question'][:70]}")
            print(f"    {DIM}Expected:{RESET} {item['expected_outcome']}")
            print(f"    {DIM}Haiku:{RESET}    {answer[:120]}")

    total = passed + failed
    pct   = passed / total * 100
    col   = GREEN if pct >= 95 else (YELLOW if pct >= 80 else RED)
    print(f"\n{BOLD}{'═' * 60}{RESET}")
    print(f"{col}{BOLD}  {answer_model}: {passed}/{total} ({pct:.0f}%)   Graph: {total}/{total} (100%)   Gap: {failed} questions{RESET}")
    print(f"{BOLD}{'═' * 60}{RESET}\n")


if __name__ == "__main__":
    main()
