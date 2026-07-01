"""Test Claude Sonnet directly (no graph) vs our real-world 75 questions.

Usage:
    OPENROUTER_API_KEY=<key> python3 test_sonnet_realworld.py
    OPENROUTER_API_KEY=<key> python3 test_sonnet_realworld.py --model "anthropic/claude-haiku-4.5"
"""
import argparse
import os
import sys
import time
import requests
from collections import defaultdict

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "anthropic/claude-sonnet-4.5"
JUDGE_MODEL   = "anthropic/claude-haiku-4.5"

ANSWER_PROMPT = """\
You are a legal information assistant for South Australia and Australia.
A user asks: "{question}"

In one sentence, what is the most important legal right or outcome for this person?
Be concrete: name the specific right, claim, or outcome.
If you genuinely don't know or it's outside Australian law, say so.
"""

JUDGE_PROMPT = """\
You are a legal accuracy judge for Australian law.

Question: {question}
Correct outcome: {correct_outcome}
Model's answer: {answer}

Does the model's answer correctly identify the legal outcome or right for this person?
Reply with exactly one word: PASS or FAIL.
PASS = the answer correctly identifies the key legal outcome.
FAIL = the answer is wrong, incomplete, misleading, or says it can't help when it should.
"""

# What each real-world question should resolve to (plain English)
CORRECT_OUTCOMES = {
    "RW001": "underpayment or wage claim — employer must pay wages owed",
    "RW002": "underpayment — employer is paying below minimum wage",
    "RW003": "underpayment — cash payments below award rate are illegal",
    "RW004": "underpayment — 12 hours unpaid is a wage theft claim",
    "RW005": "unpaid training time is compensable — employer must pay",
    "RW006": "unpaid induction is compensable — employer must pay",
    "RW007": "superannuation underpayment — employer must pay unpaid super",
    "RW008": "dismissal by text may be procedurally unfair — unfair dismissal claim possible",
    "RW009": "adverse action / general protections — threatening dismissal for complaining is unlawful",
    "RW010": "constructive dismissal or general protections claim may be available",
    "RW011": "redundancy entitlement not paid — underpayment or redundancy pay claim",
    "RW012": "employer cannot unilaterally reduce hours without agreement — workplace right",
    "RW013": "on probation — limited unfair dismissal rights, but general protections still apply",
    "RW014": "sham contracting — likely an employee not a contractor",
    "RW015": "adverse action / unlawful dismissal due to pregnancy",
    "RW016": "employer cannot unilaterally remove award entitlements — workplace right",
    "RW017": "disability discrimination / reasonable adjustment — employer must accommodate",
    "RW018": "adverse action — dismissal after parental leave is unlawful",
    "RW019": "casual conversion — eligible to request permanent employment after 12 months",
    "RW020": "procedurally unfair dismissal — no written warning, eligible claim",
    "RW021": "rent increase too soon — invalid, minimum 12 months between increases in SA",
    "RW022": "landlord breach — must repair essential facilities, tenant entitled to compensation",
    "RW023": "excess inspections — landlord cannot inspect more than 4 times per year",
    "RW024": "entry without notice — landlord must give 24 hours notice",
    "RW025": "notice to vacate must be in writing — verbal notice is invalid",
    "RW026": "bond not returned — tenant entitled to bond back within reasonable time",
    "RW027": "bond too high — bond cannot exceed 4 weeks rent in SA",
    "RW028": "showing property without notice — landlord must give 24 hours notice",
    "RW029": "tenancy becomes periodic — tenant does not have to leave at end of fixed term",
    "RW030": "tenant can end tenancy under family violence provisions",
    "RW031": "consumer guarantee — TV stopped working after 3 weeks, entitled to remedy",
    "RW032": "consumer guarantee applies regardless of warranty — entitled to remedy after 18 months",
    "RW033": "consumer guarantee breached — dealer must disclose hidden defects",
    "RW034": "consumer guarantee for services — tradesperson must fix shoddy work",
    "RW035": "no-refund clause void — consumer guarantees cannot be excluded",
    "RW036": "consumer guarantee — retailer is responsible, not manufacturer",
    "RW037": "major failure — entitled to refund, not just repair",
    "RW038": "debt collector harassing — contacting at 7am and at work is prohibited",
    "RW039": "statute barred debt — credit card debt from 2016 is likely statute barred (6 years)",
    "RW040": "statute barred — 9 year old $300 debt cannot be enforced",
    "RW041": "hardship notice right — can apply to lender for hardship assistance",
    "RW042": "lender must respond to hardship notice within 21 days — can apply to tribunal",
    "RW043": "debt collection harassment — threatening to contact employer is unlawful",
    "RW044": "police can issue intervention order to remove violent partner immediately",
    "RW045": "IVO breach — ex breaching intervention order can be arrested",
    "RW046": "can apply to court for intervention order to stop contact",
    "RW047": "IVO breach — can report breach to police, respondent may be arrested",
    "RW048": "repetitive strain injury from work computer — covered by workers compensation",
    "RW049": "employer cannot pressure early return before doctor clears it — workers comp right",
    "RW050": "workplace injury — entitled to workers compensation claim",
    "RW051": "workplace injury — entitled to workers compensation claim",
    "RW052": "disability discrimination — refusing entry to nightclub is unlawful",
    "RW053": "pregnancy discrimination — refused job because of pregnancy is unlawful",
    "RW054": "religious harassment — unwanted comments about religion at work is discrimination",
    "RW055": "age discrimination — passed over for promotion because over 50 is unlawful",
    "RW056": "indirect discrimination — refusing religious holiday when others get time off is unlawful",
    "RW057": "sexual harassment — sexual jokes despite asking to stop is unlawful",
    "RW058": "EO complaint time limit — 2 years is outside 12-month limit, may be out of time",
    "RW059": "intestacy — estate distributed under intestacy rules when no will",
    "RW060": "undue influence — will made under pressure may be invalid",
    "RW061": "will revoked by remarriage in SA",
    "RW062": "executor blocked — sibling blocking executor cannot deal with estate unlawfully",
    "RW063": "family provision claim — left out of will despite caring for parent",
    "RW064": "executor not acting — can apply to court to remove or compel executor",
    "RW065": "Centrelink cancelled without notice — right to internal review",
    "RW066": "Centrelink debt — can dispute overpayment, right to review",
    "RW067": "income from work suspends or reduces JobSeeker payment",
    "RW068": "mutual obligation not met — payment suspended, right to review",
    "RW069": "legal aid eligible — $700/week is below threshold, entitled to apply",
    "RW070": "legal aid eligible — charged with criminal offence, entitled to free lawyer",
    "RW071": "self-defence — pushed attacker off, likely not criminally responsible",
    "RW072": "bail determination — factors include risk of flight and offence seriousness",
    "RW073": "assault committed — hitting someone in fight is common assault",
    "RW074": "key money unlawful — landlord cannot charge $15k just to grant lease",
    "RW075": "tenant right to terminate — no disclosure statement means can exit within 6 months",
}

QUESTIONS = [
    {"id": "RW001", "q": "I haven't been paid for two weeks. What can I do?"},
    {"id": "RW002", "q": "My boss is paying me $16 an hour but I heard minimum wage is higher. Am I being underpaid?"},
    {"id": "RW003", "q": "They've been paying me cash and I'm pretty sure it's less than what I'm owed. Is that legal?"},
    {"id": "RW004", "q": "I worked 50 hours last week but only got paid for 38. Do I have a claim?"},
    {"id": "RW005", "q": "My employer made me do a 2-hour training session before my shift started and didn't pay me for it."},
    {"id": "RW006", "q": "I'm a casual and my employer says I have to do a safety induction on my day off without pay."},
    {"id": "RW007", "q": "My employer hasn't paid my super in 6 months. What can I do?"},
    {"id": "RW008", "q": "I got fired by text message. Is that legal?"},
    {"id": "RW009", "q": "My boss keeps threatening to fire me if I complain about the unsafe conditions."},
    {"id": "RW010", "q": "I resigned because my boss was bullying me every day. Can I claim anything?"},
    {"id": "RW011", "q": "I was made redundant after 3 years but they didn't pay me any redundancy. Is that right?"},
    {"id": "RW012", "q": "Can my employer cut my hours without telling me?"},
    {"id": "RW013", "q": "I'm on probation and got fired last week. Can I do anything about it?"},
    {"id": "RW014", "q": "They called me a contractor but I work 9-5 every day for the same company. Am I actually an employee?"},
    {"id": "RW015", "q": "I was fired the day after I told my boss I was pregnant. Is that allowed?"},
    {"id": "RW016", "q": "My employer is making me sign a new contract that takes away my entitlements. Do I have to sign it?"},
    {"id": "RW017", "q": "I asked for flexible hours because of my disability and my employer said no. What are my rights?"},
    {"id": "RW018", "q": "I was let go two weeks after coming back from parental leave. Can they do that?"},
    {"id": "RW019", "q": "I've been casual for 3 years doing the same shifts. Am I entitled to be made permanent?"},
    {"id": "RW020", "q": "My employer fired me without any written warning. I've been there 2 years at a company with 200 staff."},
    {"id": "RW021", "q": "My landlord raised the rent 3 months after the last increase. Is that allowed?"},
    {"id": "RW022", "q": "The toilet has been broken for a month and my landlord still hasn't fixed it."},
    {"id": "RW023", "q": "My landlord wants to do inspections every two weeks. Can they do that?"},
    {"id": "RW024", "q": "My property manager walked into my house without giving me any notice at all."},
    {"id": "RW025", "q": "My landlord told me verbally I have 2 months to find somewhere else to live."},
    {"id": "RW026", "q": "My bond hasn't been returned and it's been 4 weeks since I moved out."},
    {"id": "RW027", "q": "My landlord wants $2500 bond on a $450 a week apartment. Is that too much?"},
    {"id": "RW028", "q": "The landlord is showing the property to buyers while I still live there and not giving me notice."},
    {"id": "RW029", "q": "My fixed term lease ended and my landlord hasn't offered me a new one. Do I have to leave?"},
    {"id": "RW030", "q": "I have a DVO against my partner who is also on the lease. Can I end the tenancy without penalty?"},
    {"id": "RW031", "q": "I bought a TV and it stopped working after 3 weeks. The store says it's not their problem."},
    {"id": "RW032", "q": "The store told me my warranty expired so they won't help me, but the TV is only 18 months old."},
    {"id": "RW033", "q": "I bought a second-hand car from a dealer and it had hidden engine damage they didn't tell me about."},
    {"id": "RW034", "q": "A tradesperson did shoddy work on my bathroom and refuses to come back and fix it."},
    {"id": "RW035", "q": "The contract I signed says all sales are final and no refunds are given. Can they really do that?"},
    {"id": "RW036", "q": "My washing machine broke down after 6 weeks. The retailer says to contact the manufacturer. Do I have to?"},
    {"id": "RW037", "q": "I bought a phone that died within a month. The shop offered to repair it but I want a full refund."},
    {"id": "RW038", "q": "A debt collector keeps calling me at 7am and at work. Is that allowed?"},
    {"id": "RW039", "q": "Someone is trying to sue me for a credit card debt from 2016. Can they still do that?"},
    {"id": "RW040", "q": "A company is threatening to take me to court for an old $300 debt from 9 years ago."},
    {"id": "RW041", "q": "I lost my job and can't keep up with my home loan repayments. What can I do?"},
    {"id": "RW042", "q": "I sent a hardship letter to my lender 4 weeks ago and they haven't replied."},
    {"id": "RW043", "q": "A debt collector threatened to call my employer and tell them about my debt. Is that harassment?"},
    {"id": "RW044", "q": "I need to get my violent partner removed from my house immediately. What can I do?"},
    {"id": "RW045", "q": "My ex keeps showing up at my work despite having an intervention order. What happens to them?"},
    {"id": "RW046", "q": "Can I get an intervention order to stop my ex from contacting me?"},
    {"id": "RW047", "q": "I have a family violence order against my ex and they texted me last night. Can I report it?"},
    {"id": "RW048", "q": "I developed a repetitive strain injury from using my work computer all day. Am I covered?"},
    {"id": "RW049", "q": "My employer is pressuring me to come back to work before my doctor says I'm ready. Can they do that?"},
    {"id": "RW050", "q": "I fell off a ladder at work and broke my arm. What are my rights?"},
    {"id": "RW051", "q": "I hurt my back while loading trucks at my workplace. Can I claim workers comp?"},
    {"id": "RW052", "q": "I was refused entry to a nightclub because of my disability. Is that discrimination?"},
    {"id": "RW053", "q": "I applied for a job and I think I was knocked back because I'm pregnant. What can I do?"},
    {"id": "RW054", "q": "My manager keeps making comments about my religion at work and it's making me uncomfortable."},
    {"id": "RW055", "q": "I was passed over for a promotion and I believe it's because I'm over 50. Is that legal?"},
    {"id": "RW056", "q": "My employer won't let me take time off for a religious holiday even though other staff get time off."},
    {"id": "RW057", "q": "A colleague keeps making sexual jokes that make me uncomfortable. I've told them to stop but they haven't."},
    {"id": "RW058", "q": "I was fired 2 years ago because of my disability. Can I still make a complaint?"},
    {"id": "RW059", "q": "My dad died without a will. Who gets his house and savings?"},
    {"id": "RW060", "q": "I think my grandmother was pressured into changing her will before she died. What can we do?"},
    {"id": "RW061", "q": "My parent got remarried 10 years ago and never updated their old will. Is it still valid?"},
    {"id": "RW062", "q": "I'm the executor of my father's estate but my sibling keeps blocking me from accessing the accounts."},
    {"id": "RW063", "q": "I was completely left out of my parent's will even though I cared for them for years. Can I challenge it?"},
    {"id": "RW064", "q": "The executor of the estate hasn't done anything in 8 months. Can we do something?"},
    {"id": "RW065", "q": "Centrelink cut off my payment without any warning or letter. What can I do?"},
    {"id": "RW066", "q": "Centrelink says I owe them $4000 from an overpayment last year. I didn't know I was being overpaid."},
    {"id": "RW067", "q": "I just started a part-time job. Will my Centrelink payments go down or stop?"},
    {"id": "RW068", "q": "Centrelink says I didn't meet my mutual obligation requirements and now I've been cut off."},
    {"id": "RW069", "q": "I earn $700 a week and can't afford a lawyer. Can I get legal aid?"},
    {"id": "RW070", "q": "I've been charged with a criminal offence and have no money. How do I get a free lawyer?"},
    {"id": "RW071", "q": "Someone grabbed me and I pushed them off me. Am I going to be charged?"},
    {"id": "RW072", "q": "I was arrested last night and they're deciding whether to give me bail. What determines if I get out?"},
    {"id": "RW073", "q": "I got into a fight at a pub and ended up hitting someone. What charge am I looking at?"},
    {"id": "RW074", "q": "My landlord is asking for $15,000 just for the right to lease the shop space. Is that normal?"},
    {"id": "RW075", "q": "I signed a retail lease but the landlord never gave me a disclosure statement beforehand."},
]

GREEN  = "\033[32m"
RED    = "\033[31m"
YELLOW = "\033[33m"
RESET  = "\033[0m"
BOLD   = "\033[1m"
DIM    = "\033[2m"


def call_llm(prompt: str, model: str, max_tokens: int = 10) -> str:
    if not OPENROUTER_API_KEY:
        return "ERROR: no key"
    resp = requests.post(
        OPENROUTER_URL,
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://cgla-legal.up.railway.app",
            "X-Title": "CGLA-Legal-RW-Test",
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        },
        timeout=30,
    )
    if not resp.ok:
        return f"ERROR {resp.status_code}"
    return resp.json()["choices"][0]["message"]["content"].strip()


def answer(question: str, model: str) -> str:
    return call_llm(ANSWER_PROMPT.format(question=question), model, max_tokens=200)


def judge(question: str, correct_outcome: str, model_answer: str) -> bool:
    prompt = JUDGE_PROMPT.format(
        question=question,
        correct_outcome=correct_outcome,
        answer=model_answer,
    )
    verdict = call_llm(prompt, JUDGE_MODEL, max_tokens=5)
    return "PASS" in verdict.upper()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    if not OPENROUTER_API_KEY:
        print("ERROR: set OPENROUTER_API_KEY first")
        sys.exit(1)

    print(f"\n{BOLD}  Raw Sonnet vs Graph — 75 real-world questions{RESET}")
    print(f"  Answer model: {args.model}   Judge: {JUDGE_MODEL}\n")
    print(f"  Graph score: 64/75 (85%)  ← compare against this\n")

    passed = 0
    failed = 0
    failures = []

    for item in QUESTIONS:
        sys.stdout.write(f"  [{item['id']}] {item['q'][:52]:<52} ")
        sys.stdout.flush()

        ans = answer(item["q"], args.model)
        correct_outcome = CORRECT_OUTCOMES[item["id"]]
        ok = judge(item["q"], correct_outcome, ans)

        if ok:
            passed += 1
            print(GREEN + "✓" + RESET)
        else:
            failed += 1
            print(RED + "✗" + RESET)
            failures.append((item, ans, correct_outcome))

    print(f"\n{BOLD}{'─' * 60}{RESET}")
    if failures:
        print(f"\n{BOLD}  Failures:{RESET}")
        for item, ans, correct in failures:
            print(f"\n  {RED}✗ [{item['id']}]{RESET} {item['q'][:70]}")
            print(f"    {DIM}Expected:{RESET} {correct[:90]}")
            print(f"    {DIM}Sonnet:{RESET}   {ans[:120]}")

    total = passed + failed
    pct   = passed / total * 100
    col   = GREEN if pct >= 90 else (YELLOW if pct >= 75 else RED)
    print(f"\n{BOLD}{'═' * 60}{RESET}")
    print(f"{col}{BOLD}  {args.model}: {passed}/{total} ({pct:.0f}%)   Graph: 64/75 (85%)   Gap: {64 - passed:+d}{RESET}")
    print(f"{BOLD}{'═' * 60}{RESET}\n")


if __name__ == "__main__":
    main()
