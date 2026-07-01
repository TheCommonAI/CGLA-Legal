"""Real-world Australian legal question stress test.

Tests the model against questions written the way people actually type them —
colloquial, ambiguous, sometimes poorly worded. Not the benchmark's clean phrasing.

Usage:
    python3 real_world_test.py
    python3 real_world_test.py --domain employment
    python3 real_world_test.py --show-path     # print causal chain for each answer
"""
import argparse
import os
import sys
from collections import defaultdict

DB_PATH = os.path.join(os.path.dirname(__file__), "legal_graph.db")

from causal_graph import LegalCausalGraph
from seed import seed_legal_priors
from query import query_legal_graph_no_explain

_cg = LegalCausalGraph(db_path=DB_PATH)
if _cg.edge_count == 0:
    _cg.seed(seed_legal_priors())

# ── Question bank ─────────────────────────────────────────────────────────────
QUESTIONS = [

    # ── EMPLOYMENT: pay & entitlements ────────────────────────────────────────
    {"id": "RW001", "domain": "employment", "q": "I haven't been paid for two weeks. What can I do?"},
    {"id": "RW002", "domain": "employment", "q": "My boss is paying me $16 an hour but I heard minimum wage is higher. Am I being underpaid?"},
    {"id": "RW003", "domain": "employment", "q": "They've been paying me cash and I'm pretty sure it's less than what I'm owed. Is that legal?"},
    {"id": "RW004", "domain": "employment", "q": "I worked 50 hours last week but only got paid for 38. Do I have a claim?"},
    {"id": "RW005", "domain": "employment", "q": "My employer made me do a 2-hour training session before my shift started and didn't pay me for it."},
    {"id": "RW006", "domain": "employment", "q": "I'm a casual and my employer says I have to do a safety induction on my day off without pay."},
    {"id": "RW007", "domain": "employment", "q": "My employer hasn't paid my super in 6 months. What can I do?"},
    {"id": "RW008", "domain": "employment", "q": "I got fired by text message. Is that legal?"},
    {"id": "RW009", "domain": "employment", "q": "My boss keeps threatening to fire me if I complain about the unsafe conditions."},
    {"id": "RW010", "domain": "employment", "q": "I resigned because my boss was bullying me every day. Can I claim anything?"},
    {"id": "RW011", "domain": "employment", "q": "I was made redundant after 3 years but they didn't pay me any redundancy. Is that right?"},
    {"id": "RW012", "domain": "employment", "q": "Can my employer cut my hours without telling me?"},
    {"id": "RW013", "domain": "employment", "q": "I'm on probation and got fired last week. Can I do anything about it?"},
    {"id": "RW014", "domain": "employment", "q": "They called me a contractor but I work 9-5 every day for the same company. Am I actually an employee?"},
    {"id": "RW015", "domain": "employment", "q": "I was fired the day after I told my boss I was pregnant. Is that allowed?"},
    {"id": "RW016", "domain": "employment", "q": "My employer is making me sign a new contract that takes away my entitlements. Do I have to sign it?"},
    {"id": "RW017", "domain": "employment", "q": "I asked for flexible hours because of my disability and my employer said no. What are my rights?"},
    {"id": "RW018", "domain": "employment", "q": "I was let go two weeks after coming back from parental leave. Can they do that?"},
    {"id": "RW019", "domain": "employment", "q": "I've been casual for 3 years doing the same shifts. Am I entitled to be made permanent?"},
    {"id": "RW020", "domain": "employment", "q": "My employer fired me without any written warning. I've been there 2 years at a company with 200 staff."},

    # ── TENANCY ───────────────────────────────────────────────────────────────
    {"id": "RW021", "domain": "tenancy", "q": "My landlord raised the rent 3 months after the last increase. Is that allowed?"},
    {"id": "RW022", "domain": "tenancy", "q": "The toilet has been broken for a month and my landlord still hasn't fixed it."},
    {"id": "RW023", "domain": "tenancy", "q": "My landlord wants to do inspections every two weeks. Can they do that?"},
    {"id": "RW024", "domain": "tenancy", "q": "My property manager walked into my house without giving me any notice at all."},
    {"id": "RW025", "domain": "tenancy", "q": "My landlord told me verbally I have 2 months to find somewhere else to live."},
    {"id": "RW026", "domain": "tenancy", "q": "My bond hasn't been returned and it's been 4 weeks since I moved out."},
    {"id": "RW027", "domain": "tenancy", "q": "My landlord wants $2500 bond on a $450 a week apartment. Is that too much?"},
    {"id": "RW028", "domain": "tenancy", "q": "The landlord is showing the property to buyers while I still live there and not giving me notice."},
    {"id": "RW029", "domain": "tenancy", "q": "My fixed term lease ended and my landlord hasn't offered me a new one. Do I have to leave?"},
    {"id": "RW030", "domain": "tenancy", "q": "I have a DVO against my partner who is also on the lease. Can I end the tenancy without penalty?"},

    # ── CONSUMER ──────────────────────────────────────────────────────────────
    {"id": "RW031", "domain": "consumer", "q": "I bought a TV and it stopped working after 3 weeks. The store says it's not their problem."},
    {"id": "RW032", "domain": "consumer", "q": "The store told me my warranty expired so they won't help me, but the TV is only 18 months old."},
    {"id": "RW033", "domain": "consumer", "q": "I bought a second-hand car from a dealer and it had hidden engine damage they didn't tell me about."},
    {"id": "RW034", "domain": "consumer", "q": "A tradesperson did shoddy work on my bathroom and refuses to come back and fix it."},
    {"id": "RW035", "domain": "consumer", "q": "The contract I signed says all sales are final and no refunds are given. Can they really do that?"},
    {"id": "RW036", "domain": "consumer", "q": "My washing machine broke down after 6 weeks. The retailer says to contact the manufacturer. Do I have to?"},
    {"id": "RW037", "domain": "consumer", "q": "I bought a phone that died within a month. The shop offered to repair it but I want a full refund."},

    # ── DEBT / HARDSHIP ───────────────────────────────────────────────────────
    {"id": "RW038", "domain": "debt", "q": "A debt collector keeps calling me at 7am and at work. Is that allowed?"},
    {"id": "RW039", "domain": "debt", "q": "Someone is trying to sue me for a credit card debt from 2016. Can they still do that?"},
    {"id": "RW040", "domain": "debt", "q": "A company is threatening to take me to court for an old $300 debt from 9 years ago."},
    {"id": "RW041", "domain": "debt", "q": "I lost my job and can't keep up with my home loan repayments. What can I do?"},
    {"id": "RW042", "domain": "debt", "q": "I sent a hardship letter to my lender 4 weeks ago and they haven't replied."},
    {"id": "RW043", "domain": "debt", "q": "A debt collector threatened to call my employer and tell them about my debt. Is that harassment?"},

    # ── FAMILY VIOLENCE / IVO ─────────────────────────────────────────────────
    {"id": "RW044", "domain": "family_violence", "q": "I need to get my violent partner removed from my house immediately. What can I do?"},
    {"id": "RW045", "domain": "family_violence", "q": "My ex keeps showing up at my work despite having an intervention order. What happens to them?"},
    {"id": "RW046", "domain": "family_violence", "q": "Can I get an intervention order to stop my ex from contacting me?"},
    {"id": "RW047", "domain": "family_violence", "q": "I have a family violence order against my ex and they texted me last night. Can I report it?"},

    # ── WORKERS COMPENSATION ──────────────────────────────────────────────────
    {"id": "RW048", "domain": "workers_comp", "q": "I developed a repetitive strain injury from using my work computer all day. Am I covered?"},
    {"id": "RW049", "domain": "workers_comp", "q": "My employer is pressuring me to come back to work before my doctor says I'm ready. Can they do that?"},
    {"id": "RW050", "domain": "workers_comp", "q": "I fell off a ladder at work and broke my arm. What are my rights?"},
    {"id": "RW051", "domain": "workers_comp", "q": "I hurt my back while loading trucks at my workplace. Can I claim workers comp?"},

    # ── EQUAL OPPORTUNITY / DISCRIMINATION ────────────────────────────────────
    {"id": "RW052", "domain": "equal_opportunity", "q": "I was refused entry to a nightclub because of my disability. Is that discrimination?"},
    {"id": "RW053", "domain": "equal_opportunity", "q": "I applied for a job and I think I was knocked back because I'm pregnant. What can I do?"},
    {"id": "RW054", "domain": "equal_opportunity", "q": "My manager keeps making comments about my religion at work and it's making me uncomfortable."},
    {"id": "RW055", "domain": "equal_opportunity", "q": "I was passed over for a promotion and I believe it's because I'm over 50. Is that legal?"},
    {"id": "RW056", "domain": "equal_opportunity", "q": "My employer won't let me take time off for a religious holiday even though other staff get time off."},
    {"id": "RW057", "domain": "equal_opportunity", "q": "A colleague keeps making sexual jokes that make me uncomfortable. I've told them to stop but they haven't."},
    {"id": "RW058", "domain": "equal_opportunity", "q": "I was fired 2 years ago because of my disability. Can I still make a complaint?"},

    # ── WILLS & ESTATES ───────────────────────────────────────────────────────
    {"id": "RW059", "domain": "wills", "q": "My dad died without a will. Who gets his house and savings?"},
    {"id": "RW060", "domain": "wills", "q": "I think my grandmother was pressured into changing her will before she died. What can we do?"},
    {"id": "RW061", "domain": "wills", "q": "My parent got remarried 10 years ago and never updated their old will. Is it still valid?"},
    {"id": "RW062", "domain": "wills", "q": "I'm the executor of my father's estate but my sibling keeps blocking me from accessing the accounts."},
    {"id": "RW063", "domain": "wills", "q": "I was completely left out of my parent's will even though I cared for them for years. Can I challenge it?"},
    {"id": "RW064", "domain": "wills", "q": "The executor of the estate hasn't done anything in 8 months. Can we do something?"},

    # ── SOCIAL SECURITY / CENTRELINK ─────────────────────────────────────────
    {"id": "RW065", "domain": "social_security", "q": "Centrelink cut off my payment without any warning or letter. What can I do?"},
    {"id": "RW066", "domain": "social_security", "q": "Centrelink says I owe them $4000 from an overpayment last year. I didn't know I was being overpaid."},
    {"id": "RW067", "domain": "social_security", "q": "I just started a part-time job. Will my Centrelink payments go down or stop?"},
    {"id": "RW068", "domain": "social_security", "q": "Centrelink says I didn't meet my mutual obligation requirements and now I've been cut off."},

    # ── LEGAL AID ─────────────────────────────────────────────────────────────
    {"id": "RW069", "domain": "legal_aid", "q": "I earn $700 a week and can't afford a lawyer. Can I get legal aid?"},
    {"id": "RW070", "domain": "legal_aid", "q": "I've been charged with a criminal offence and have no money. How do I get a free lawyer?"},

    # ── CRIMINAL ─────────────────────────────────────────────────────────────
    {"id": "RW071", "domain": "criminal", "q": "Someone grabbed me and I pushed them off me. Am I going to be charged?"},
    {"id": "RW072", "domain": "criminal", "q": "I was arrested last night and they're deciding whether to give me bail. What determines if I get out?"},
    {"id": "RW073", "domain": "criminal", "q": "I got into a fight at a pub and ended up hitting someone. What charge am I looking at?"},

    # ── COMMERCIAL LEASE ─────────────────────────────────────────────────────
    {"id": "RW074", "domain": "commercial_lease", "q": "My landlord is asking for $15,000 just for the right to lease the shop space. Is that normal?"},
    {"id": "RW075", "domain": "commercial_lease", "q": "I signed a retail lease but the landlord never gave me a disclosure statement beforehand."},
]

# ── Colours ───────────────────────────────────────────────────────────────────
GREEN  = "\033[32m"
RED    = "\033[31m"
YELLOW = "\033[33m"
CYAN   = "\033[36m"
RESET  = "\033[0m"
BOLD   = "\033[1m"
DIM    = "\033[2m"

def col(text, code):
    return code + text + RESET if sys.stdout.isatty() else text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain",    help="Filter to one domain")
    parser.add_argument("--show-path", action="store_true", help="Print causal chain for each answer")
    args = parser.parse_args()

    items = QUESTIONS
    if args.domain:
        items = [q for q in items if args.domain.lower() in q["domain"].lower()]

    answered  = 0
    unanswered = 0
    by_domain: dict = defaultdict(lambda: {"answered": 0, "unanswered": 0})

    print(f"\n{col('═' * 65, BOLD)}")
    print(f"{col(f'  Real-World Stress Test — {len(items)} questions', BOLD)}")
    print(f"{col('═' * 65, BOLD)}\n")

    for item in items:
        result = query_legal_graph_no_explain(item["q"], _cg)
        outcome = result.get("outcome", "outside_scope")
        jx = result.get("jurisdiction", "")
        is_answered = outcome != "outside_scope"

        if is_answered:
            answered += 1
            by_domain[item["domain"]]["answered"] += 1
            tick = col("✓", GREEN)
            outcome_str = col(outcome.replace("_", " "), GREEN)
            jx_str = col(f"[{jx}]", DIM)
        else:
            unanswered += 1
            by_domain[item["domain"]]["unanswered"] += 1
            tick = col("✗", RED)
            outcome_str = col("outside scope", RED)
            jx_str = ""

        print(f"  {tick} {col(item['id'], DIM)}  {item['q'][:62]:<62}")
        print(f"       → {outcome_str} {jx_str}")

        if args.show_path and is_answered:
            path = result.get("causal_path", [])
            for step in path[:3]:
                c = step.get("cause", "").replace("_", " ")
                e = step.get("effect", "").replace("_", " ")
                stat = step.get("statute", "")
                print(f"         {col(c, DIM)} → {e}  {col(stat, DIM)}")
        print()

    # ── Summary ───────────────────────────────────────────────────────────────
    total = answered + unanswered
    pct   = answered / total * 100

    print(f"\n{col('─' * 65, DIM)}")
    print(f"\n{col('  Domain breakdown:', BOLD)}")
    print(f"  {col(f'  {'Domain':<22} {'Answered':>8} {'Missed':>8} {'Rate':>6}', DIM)}")
    print(f"  {col('  ' + '─' * 48, DIM)}")
    for domain, stats in sorted(by_domain.items()):
        a = stats["answered"]
        u = stats["unanswered"]
        r = a / (a + u) * 100
        rc = GREEN if r == 100 else (YELLOW if r >= 50 else RED)
        print(f"    {domain:<22} {col(str(a), GREEN):>8}  {col(str(u), RED) if u else '   0':>8}  {col(f'{r:.0f}%', rc):>6}")

    print(f"\n{col('═' * 65, BOLD)}")
    overall_col = GREEN if pct >= 90 else (YELLOW if pct >= 70 else RED)
    print(f"{col(f'  {answered}/{total} answered ({pct:.0f}%)   {unanswered} outside scope', overall_col + BOLD)}")
    print(f"{col('═' * 65, BOLD)}\n")


if __name__ == "__main__":
    main()
