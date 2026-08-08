"""Fact library for knowledge-grounded entailment.

Every graph cause-node is a *hypothesis* in an NLI (natural-language inference)
sense: given the user's situation (the premise), does it entail this fact?

To ask that question well, each fact needs a plain-English description — not just
its snake_case name. This module supplies those descriptions.

Two sources, in priority order:
  1. FACT_DESCRIPTIONS below — hand-curated for high-traffic facts. These are the
     ones real users hit, and description quality directly drives entailment quality.
  2. A generated sidecar `fact_descriptions.json` (optional) — produced by
     build_fact_descriptions.py for the long tail. Hand-editable.
  3. humanize() — a last-resort fallback that de-snake-cases the node name.

The graph itself supplies the statute citation, which we append as extra grounding
context so the entailment judge knows *which law* the fact belongs to.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

_SIDECAR_PATH = os.path.join(os.path.dirname(__file__), "fact_descriptions.json")
_EXAMPLES_PATH = os.path.join(os.path.dirname(__file__), "fact_examples.json")

# ── Hand-curated descriptions for high-traffic facts ─────────────────────────────
# Keep these accurate to the statute. Each value: a one-sentence description of what
# must be true in the user's situation for the fact to hold, plus a few example
# phrasings a real person might use (these seed the retrieval embeddings and give the
# entailment judge concrete anchors). Descriptions are written as testable claims.
FACT_DESCRIPTIONS: Dict[str, Dict[str, object]] = {
    # ── Residential tenancy (SA) ─────────────────────────────────────────────────
    "tenant_is_boarder_or_lodger": {
        "desc": "The person is a boarder or lodger — the landlord lives in the same premises and provides services like meals or cleaning — rather than a standard tenant.",
        "eg": ["I board with the owner who lives in the same house", "I'm a lodger, the landlord lives here too and cooks meals"],
    },
    "notice_not_in_writing": {
        "desc": "The user explicitly says the landlord gave a termination/eviction notice verbally, by phone, by text, or otherwise NOT in proper written form. Do NOT select this just because the user says they 'got a notice' without describing how it was delivered.",
        "eg": ["my landlord told me over the phone to leave", "he just said it, nothing in writing", "she texted me to move out",
               "got a verbal eviction", "they sent it by sms not a formal letter"],
    },
    "notice_in_writing": {
        "desc": "The user explicitly says the termination notice was given in writing (a letter, email, or signed notice). Do NOT infer this from silence.",
        "eg": ["I got a written eviction letter", "he emailed me a formal notice", "the notice was on paper"],
    },
    "tenancy_is_periodic": {
        "desc": "The tenancy is periodic (rolling week-to-week or month-to-month) with no current fixed term.",
        "eg": ["I'm on a month-to-month lease", "my fixed term ended and I'm just rolling on"],
    },
    "notice_period_at_least_90_days": {
        "desc": "The landlord gave at least 90 days notice to end a periodic tenancy with no reason, AND the user states the actual number of days.",
        "eg": ["they gave me 90 days notice", "I got 4 months to move out"],
    },
    "notice_period_less_than_90_days": {
        "desc": "The landlord gave fewer than 90 days notice to end a periodic tenancy with no reason, AND the user states the actual number of days. Do NOT select this if the user only says they 'got a notice' without a day count.",
        "eg": ["I only got 30 days notice with no reason", "they gave me 60 days to leave"],
    },
    "insufficient_facts_for_determination": {
        "desc": "The user has described a situation that could lead to a legal conclusion, but they have not supplied the decisive facts needed to reach it. Examples: 'I got a notice' without saying how it was delivered or how long it gave; 'my landlord entered' without saying what notice was given; 'I was fired unfairly' without saying whether there was a valid reason or procedure. Select this instead of guessing.",
        "eg": ["I got a notice to leave — is it valid?", "my landlord entered my property without permission",
               "I was fired unfairly, what can I do?", "can my landlord increase my rent whenever they want?"],
    },
    # The bond cap has two tiers (RTA s.61(3)): four weeks rent at or below the
    # prescribed $800/week, six weeks above it. So the bond is described as three
    # bands, and only the middle one needs the rent level to resolve. Each band is
    # written to be judged on its own — a band that only makes sense once you have
    # read a neighbouring band's description is a band the judge will misapply.
    "bond_within_4_weeks_rent": {
        "desc": "The rental bond asked for is four weeks of rent or less. Select this whenever the bond works out at four weeks of rent or under, at any rent level.",
        "eg": ["the bond equals 4 weeks rent", "bond is the same as a month's rent", "they asked for a $2000 bond on $500 a week"],
    },
    "bond_between_4_and_6_weeks_rent": {
        "desc": "The rental bond asked for is more than four weeks of rent but not more than six weeks of rent. Select this on the size of the bond alone — do not try to decide whether it is lawful, and do not require the user to have mentioned their rent.",
        "eg": ["they want 5 weeks rent as bond", "the bond is 6 weeks of rent", "they're asking $4500 bond and rent is $900 a week"],
    },
    "bond_exceeds_6_weeks_rent": {
        "desc": "The rental bond asked for is more than six weeks of rent. Select this whenever the bond works out at over six weeks of rent, at any rent level.",
        "eg": ["they want a $5000 bond on $500 a week", "the bond is two months and then some", "they asked for 8 weeks rent up front as bond"],
    },
    "weekly_rent_above_prescribed_bond_rate": {
        "desc": "The user states a weekly rent figure and it is more than $800 per week. Only select this if the user actually gave a rent amount.",
        "eg": ["rent is $900 a week", "we pay $1,200 per week", "the rent is $850 weekly"],
    },
    "weekly_rent_at_or_below_prescribed_bond_rate": {
        "desc": "The user states a weekly rent figure and it is $800 per week or less. Only select this if the user actually gave a rent amount.",
        "eg": ["rent is $500 a week", "we pay $780 per week", "the rent is $300 weekly"],
    },
    "weekly_rent_not_stated": {
        "desc": "The user is asking about a rental bond but has not said what the rent actually is. Select this only when a bond is in issue and no weekly rent figure appears anywhere in what the user said.",
        "eg": ["they want 5 weeks rent as a bond, is that allowed?", "is a bond of more than a month legal?"],
    },
    "second_bond_required_for_same_tenancy": {
        "desc": "The landlord is demanding a second, additional bond for a tenancy where a bond has already been paid.",
        "eg": ["they want another bond on top of the one I already paid", "my landlord is asking for a second bond for the same place"],
    },
    "bond_increase_within_2_years_of_last_bond": {
        "desc": "The landlord is requiring the tenant to top up the bond, and less than two years have passed since the bond was first paid or last increased.",
        "eg": ["they want more bond and I only paid it last year", "landlord is asking to increase the bond after 8 months"],
    },
    "bond_increase_notice_less_than_60_days": {
        "desc": "The landlord gave written notice requiring an increase in the bond, and the notice allows less than 60 days to pay it.",
        "eg": ["they gave me 3 weeks to pay extra bond", "the notice to top up the bond only gave me a month"],
    },
    "bond_return_disputed_by_landlord": {
        "desc": "The tenancy has ended and the landlord is refusing to return, or is withholding, the bond.",
        "eg": ["my landlord won't give my bond back", "they're keeping my bond after I moved out"],
    },
    "bond_not_lodged_with_cbs": {
        "desc": "The landlord did not lodge the bond with Consumer and Business Services as required.",
        "eg": ["they never lodged my bond with CBS", "I don't think the bond was registered anywhere"],
    },
    "entry_without_24_hours_notice": {
        "desc": "The landlord entered, or plans to enter, the property WITHOUT giving the required written notice (or without any notice/consent), AND the user explicitly describes that lack of notice. Do NOT select this if the user only says the landlord entered or plans an inspection without also saying notice was absent or inadequate.",
        "eg": ["the landlord let himself in with no notice", "she just showed up and walked in",
               "they came in while I was out without telling me",
               "they keep bringing people through while I live here with no warning",
               "showing the property to buyers while I'm still here and they never told me",
               "got a text saying they're popping round tomorrow to have a look"],
    },
    "tenant_asks_about_rent_increase_rules": {
        "desc": "The user asks a general question about when or how often a landlord can raise rent, without providing specific facts about their own tenancy (e.g. no last-increase date, no notice period mentioned). Select this instead of inventing a rent-increase timing violation.",
        "eg": ["can my landlord increase rent whenever they want?", "how often can rent go up in SA?",
               "is there a limit to how much rent can be raised?"],
    },
    "landlord_entry_insufficient_notice": {
        "desc": "The landlord is entering for a routine inspection with less than the required 7 days notice.",
        "eg": ["they want to inspect tomorrow", "only gave me 2 days notice for an inspection"],
    },
    "more_than_4_inspections_per_year": {
        "desc": "The landlord is conducting more than four routine inspections in a twelve-month period.",
        "eg": ["they inspect the place 6 times a year", "this is the fifth inspection this year"],
    },
    "no_written_tenancy_agreement": {
        "desc": "The tenant is renting without any written tenancy agreement / lease.",
        "eg": ["we never signed a lease", "it's just a verbal arrangement, nothing on paper"],
    },
    "one_of_joint_tenants_vacates": {
        "desc": "One of several co-tenants named on the lease has moved out, leaving the others.",
        "eg": ["my housemate on the lease moved out", "one of the flatmates left and now it's just us"],
    },
    "landlord_selling_property": {
        "desc": "The landlord is selling the rented property while the tenant still lives there.",
        "eg": ["my landlord is selling the house I'm renting", "the place is on the market and I'm still in it"],
    },
    "rent_increased_within_12_months": {
        "desc": "The rent has been increased again within twelve months of the last increase.",
        "eg": ["they raised the rent twice this year", "rent went up again only 6 months later"],
    },
    "fixed_term_expired_without_new_agreement": {
        "desc": "A fixed-term lease has ended and no new agreement has been signed.",
        "eg": ["my fixed term lease expired and nothing new was signed", "the lease finished and they haven't given me a new one"],
    },
    "intervention_order_held_by_tenant": {
        "desc": "The tenant holds a family-violence intervention order and wants to end the tenancy.",
        "eg": ["I have an intervention order and need to break my lease", "there's a protection order and I have to leave the rental"],
    },

    # ── Employment / Fair Work (federal) ─────────────────────────────────────────
    "employer_dismisses_employee_without_valid_reason": {
        "desc": "The user explicitly states the employer dismissed them AND explicitly states there was no valid reason relating to capacity or conduct, or explicitly says 'no reason was given'. Do NOT select this just because the user says 'I was fired unfairly' or 'I was sacked' — 'unfairly' is the user's legal conclusion, not a fact.",
        "eg": ["I was fired and they never gave me a reason", "they sacked me for no reason",
               "got shown the door with no warning and no reason given",
               "dismissed without cause after eight months"],
    },
    "employee_states_dismissal_without_details": {
        "desc": "The user says they were dismissed, sacked, or fired, but does NOT provide the decisive facts needed (tenure, employer size, reason given, procedure followed, time since dismissal). Select this instead of guessing the specific dismissal outcome.",
        "eg": ["I was fired unfairly, do I have options?", "got sacked, what can I do?",
               "I lost my job, can I claim unfair dismissal?"],
    },
    "employed_less_than_6_months": {
        "desc": "The employee had worked for the employer less than 6 months (small-business minimum period) at dismissal.",
        "eg": ["I'd only been there 4 months when they let me go", "sacked after 5 months at a small business"],
    },
    "employed_less_than_12_months": {
        "desc": "The employee had worked for the employer less than 12 months (large-employer minimum period would still be 6; this is the general shorthand) at dismissal.",
        "eg": ["I was dismissed after 8 months", "let go before I'd been there a year"],
    },
    "dismissal_is_genuine_redundancy": {
        "desc": "The dismissal was a genuine redundancy — the job itself is no longer required.",
        "eg": ["they made my position redundant", "the role was abolished, it wasn't about me"],
    },
    "employee_forced_to_resign_by_employer_conduct": {
        "desc": "The employee resigned but was effectively forced out by the employer's conduct (constructive dismissal).",
        "eg": ["they made my life hell until I quit", "I had no choice but to resign because of how they treated me"],
    },
    "employer_underpays_wages": {
        "desc": "The employer paid less than the wages the employee was legally entitled to.",
        "eg": ["I'm being paid below the award", "they underpaid me for months"],
    },
    "employer_requires_unpaid_mandatory_training": {
        "desc": "The employer required the employee to do mandatory training or work without paying for that time.",
        "eg": ["I had to do induction modules unpaid", "they make us do training off the clock"],
    },
    "employee_asks_about_pay_for_mandatory_training": {
        "desc": "The user is asking whether they must be paid for mandatory training or induction their employer requires them to do — they have not said the training was actually unpaid, they are asking the rule.",
        "eg": ["do i have to be paid for mandatory training?", "should i be paid for induction modules?",
               "are they allowed to make me do training for free?"],
    },
    "accrued_annual_leave_not_paid_on_termination": {
        "desc": "The employee's accrued but unused annual leave was not paid out when their employment ended.",
        "eg": ["they didn't pay my leave when I left", "I had annual leave owing and got nothing for it"],
    },
    "employer_fails_to_pay_entitlements_on_termination": {
        "desc": "The employer failed to pay wages or other entitlements owed AFTER the employment relationship ended (e.g. final pay, accrued leave, redundancy pay). Only select this if the user explicitly says their employment has ended.",
        "eg": ["they didn't pay my final pay after I left", "owed money when my job ended and they never paid it"],
    },
    "merits_test_not_obviously_failed": {
        "desc": "There is no obvious reason the case would fail Legal Aid SA's merits test (e.g. it is not clearly hopeless or only about a minor dispute).",
        "eg": ["the case has reasonable prospects", "not a trivial or hopeless matter"],
    },
    "disposable_income_estimated_below_threshold": {
        "desc": "The user's disposable income (gross income less tax, housing costs, childcare, maintenance) appears to fall below Legal Aid SA's means test, based on what they stated.",
        "eg": ["after rent and bills there's nothing left", "low disposable income"],
    },
    "employer_takes_adverse_action_for_exercising_workplace_right": {
        "desc": "The employer took, or THREATENED, adverse action (demotion, dismissal, threats, cut hours) against the employee for exercising a workplace right such as raising a safety concern or making a complaint. A threat of dismissal counts as adverse action.",
        "eg": ["they cut my hours after I complained about safety", "I got demoted for raising an issue with HR",
               "my boss keeps threatening to fire me every time I raise safety concerns",
               "threatening to give me the boot whenever I flag a problem",
               "threatened with the sack for complaining about conditions",
               "they keep threatening to let me go because I speak up about safety"],
    },
    "employer_unilaterally_reduces_agreed_hours": {
        "desc": "The employer reduced the employee's agreed hours without the employee's consent.",
        "eg": ["they slashed my hours without asking", "my guaranteed hours were cut unilaterally"],
    },
    "casual_employed_12_months_with_regular_pattern": {
        "desc": "A casual employee has worked 12 months with a regular, systematic pattern of hours (casual conversion).",
        "eg": ["I've been a regular casual for over a year", "same shifts every week as a casual for 12 months"],
    },
    "casual_employed_6_months_with_regular_pattern": {
        "desc": "A casual employee has worked 6 months with a regular, systematic pattern of hours.",
        "eg": ["regular casual for about 6 months", "steady casual shifts for half a year"],
    },
    "putative_employer_failed_to_pay_superannuation": {
        "desc": "The employer failed to pay the employee's superannuation contributions.",
        "eg": ["my super hasn't been paid", "no superannuation went into my fund"],
    },
    "worker_labelled_contractor_but_controlled_like_employee": {
        "desc": "The person is called a 'contractor' but is engaged like an employee — set hours, using the employer's equipment, working under the employer's direction and control (sham contracting).",
        "eg": ["they call me a contractor but I work set hours with their gear under their orders",
               "labelled a contractor but I'm treated exactly like an employee",
               "on paper I'm a contractor but they control everything I do"],
    },

    # ── Equal opportunity (SA) ──────────────────────────────────────────────────
    "discrimination_complaint_within_12_months": {
        "desc": "A discrimination complaint is being made within 12 months of the conduct.",
        "eg": ["it happened last month, can I complain", "the discrimination was recent, well within a year"],
    },
    "discrimination_complaint_outside_12_months": {
        "desc": "A discrimination complaint relates to conduct more than 12 months ago (likely out of time).",
        "eg": ["this happened two years ago", "the discrimination was ages ago, I never followed up"],
    },
    "apparently_neutral_condition_disadvantages_protected_group": {
        "desc": "A rule that looks neutral in fact disadvantages people with a protected attribute (indirect discrimination).",
        "eg": ["the policy applies to everyone but really hurts disabled staff", "a neutral rule that disadvantages women"],
    },
    "employer_did_not_take_reasonable_steps_to_prevent_harassment": {
        "desc": "The employer failed to take reasonable steps to prevent sexual or other harassment at work.",
        "eg": ["they ignored the harassment complaints", "management did nothing to stop it"],
    },
    "reasonable_adjustment_not_provided_for_disability": {
        "desc": "The employer refused to make a reasonable adjustment for the person's disability or injury (e.g. equipment, modified duties) that would not have caused significant cost or hardship.",
        "eg": ["my doctor recommended a standing desk for my back and my employer refused",
               "they won't make any adjustments for my disability",
               "refused a simple accommodation for my medical condition even though it was cheap"],
    },

    # ── Consumer (ACL, federal) ─────────────────────────────────────────────────
    "consumer_guarantee_breached": {
        "desc": "A product or service failed a consumer guarantee — e.g. it's faulty, not of acceptable quality, or not fit for purpose.",
        "eg": ["the laptop I bought is faulty", "it stopped working after a week", "the product is defective"],
    },
    "consumer_guarantee_major_failure": {
        "desc": "The failure is major — the consumer would not have bought it had they known, or it's substantially unfit — entitling them to choose a refund.",
        "eg": ["the engine completely failed, the car is undriveable", "it's totally broken and unusable"],
    },
    "trader_attempts_to_exclude_consumer_guarantee": {
        "desc": "The trader is trying to exclude, limit, or contract out of consumer guarantees (e.g. 'no refunds').",
        "eg": ["they say no refunds under any circumstances", "the receipt says all sales final"],
    },
    "debt_collector_uses_harassment_or_coercion": {
        "desc": "A debt collector is using harassment, coercion, or undue pressure — repeated calls, threats, intimidation, or other prohibited conduct. 'Keeps calling' alone is not enough unless the user describes pressure or frequency.",
        "eg": ["the debt collector keeps calling me 10 times a day", "they're threatening and harassing me over the debt",
               "they yelled at me and said they'd ruin me", "calling my family and employer to shame me"],
    },
    "debtor_asks_about_collection_call_rights": {
        "desc": "The user asks a general question about what a debt collector can or cannot do, without describing specific harassing or coercive conduct. Select this instead of inferring harassment from 'keeps calling'.",
        "eg": ["a debt collector keeps calling me, what are my rights?",
               "debt collector is chasing me, what can they legally do?",
               "can a debt collector call me every day?"],
    },

    # ── Debt / credit (federal) ─────────────────────────────────────────────────
    "borrower_experiencing_financial_hardship": {
        "desc": "The borrower is experiencing genuine financial hardship and cannot meet repayments.",
        "eg": ["I can't keep up with my loan repayments", "I've lost my job and can't pay the mortgage"],
    },
    "lender_fails_to_respond_to_hardship_notice": {
        "desc": "The lender did not respond to the borrower's hardship notice within the required time.",
        "eg": ["I sent a hardship notice and heard nothing back", "the bank ignored my hardship request"],
    },

    # ── Wills / estates (SA) ────────────────────────────────────────────────────
    "executor_obstructs_beneficiary_access": {
        "desc": "The executor of an estate is obstructing a beneficiary's access to information or assets.",
        "eg": ["the executor won't tell me anything about the estate", "my sibling is executor and is blocking me"],
    },

    # ── Areas added 2026-07 ─────────────────────────────────────────────────────
    # These went in with no descriptions, so retrieval saw only the un-snake-cased
    # node name ("employee required to work public holiday") and colloquial
    # phrasings could not reach them. Every one of them failed the paraphrase
    # benchmark for exactly that reason. Descriptions scale with the number of
    # FACTS; keyword rules scale with the number of PHRASINGS — this is the
    # cheaper list to maintain, and it is the one that generalises.
    #
    # IMPORTANT: examples here must NOT be copied from paraphrase_benchmark.json.
    # These strings are embedded for retrieval, so pasting a benchmark question in
    # trains on the test set and the score stops meaning anything. A first pass at
    # this block did exactly that and produced a fake 100%. Write phrasings that
    # cover the same ground differently; tests/test_no_benchmark_leakage.py fails
    # the build if a benchmark question reappears here.
    "employee_required_to_work_public_holiday": {
        "desc": "The employee's employer is requiring or rostering them to work on a public holiday, and they want to know whether they can refuse.",
        "eg": ["rostered on for australia day and i dont want to do it",
               "they put me down for good friday without asking",
               "am i able to knock back a shift on a gazetted holiday",
               "work wants me in on anzac day, can i say no",
               "is it compulsory to turn up on a public holiday"],
    },
    "employee_asks_if_paid_for_public_holiday_not_worked": {
        # The statutory default lives HERE, in the fact it defaults TO. It used to be
        # stated only inside employee_has_no_ordinary_hours_on_public_holiday's
        # description as a cross-reference ("...use X instead"). The entailment judge
        # scores each candidate on its own, so it read this fact's precondition
        # ("NORMALLY works that day"), found the user had not said that, and selected
        # nothing at all — E008 returned outside_scope on the production config while
        # passing on the dev config. A default the judge only sees while evaluating a
        # DIFFERENT hypothesis is a default it cannot apply.
        "desc": "An employee is asking whether they are still paid for a public holiday "
                "they did not work. This is the DEFAULT case and payment IS owed: under the "
                "NES an employee is paid at their base rate for the ordinary hours they "
                "would have worked on that day. Select this whenever someone asks about pay "
                "for a public holiday they had off, EVEN IF they do not say whether they "
                "normally work that day — do not require them to state their roster. Only "
                "prefer employee_has_no_ordinary_hours_on_public_holiday if the user "
                "explicitly says they are casual or part-time AND explicitly says that day "
                "is not one they work.",
        "eg": ["do i still get my normal wage for a day i had off for the holiday, i was rostered on that day",
               "does the business have to pay me for good friday even though i wasnt in, i usually work fridays",
               "my regular shift is boxing day every year, do i lose that days money by not working it",
               "whats owed to me for a gazetted day i didnt end up working, its normally one of my rostered days",
               "the office shut for the holiday and i wasnt in, am i out of pocket",
               "i had the gazetted day off, does that come out of my pay"],
    },
    "employee_has_no_ordinary_hours_on_public_holiday": {
        "desc": "The public holiday fell on a day this employee would NOT have worked anyway, regardless of the holiday — e.g. a casual who explicitly says they weren't rostered that day, or a part-timer who explicitly says their fixed work days don't include that day of the week. Select this ONLY if the user explicitly states they are casual/part-time AND explicitly states they were not rostered or don't work that day of the week. If the user just says they had the day off / didn't work it, WITHOUT stating why or their employment pattern, that is NOT this fact — use employee_asks_if_paid_for_public_holiday_not_worked instead, since the default NES position is that payment is owed.",
        "eg": ["im casual and simply wasnt on the roster that day at all, do they owe me anything",
               "my part time days dont include mondays, and easter monday landed on a monday this year",
               "casual staff werent called in that week, holiday or not, is that a problem",
               "i never work fridays as a part timer, and the holiday happened to fall on a friday"],
    },
    "employee_asks_about_long_service_leave_sa": {
        "desc": "A long-serving employee is asking the GENERAL question of whether/when they qualify for long service leave, WITHOUT stating a specific number of years already served — e.g. asking about the rule itself, or a milestone still in the future. If the user states a specific number of years of continuous service already completed, prefer employee_has_10_years_continuous_service_sa (10+) or employee_leaves_after_7_years_continuous_service_sa (7-9) instead.",
        "eg": ["whats the go with LSL",
               "after how many years do you get that extra long leave",
               "is long service leave a real entitlement or just a bonus",
               "when does that long service thing kick in"],
    },
    "employee_has_10_years_continuous_service_sa": {
        "desc": "An employee explicitly states they have completed 10 or more years of continuous service with the same employer, and is asking about their long service leave entitlement. This is the FULL entitlement case (13 weeks paid leave) — select only when the stated years is 10 or more.",
        "eg": ["been with the same mob a decade now, am i owed extra holidays",
               "just ticked over 12 years at this job, whats my long service leave",
               "clocked up 10 years continuous service here, what leave does that give me",
               "a decade with one employer, does that unlock long service leave"],
    },
    "employee_leaves_after_7_years_continuous_service_sa": {
        "desc": "An employee explicitly states a specific number of years of continuous service between 7 and 9 (inclusive) — short of the 10-year full entitlement — and is leaving or asking about a payout. This is the PRO-RATA case, distinct from the full 10-year entitlement above. Only applies to an ORDINARY resignation/redundancy/retirement departure — if the employee says they were dismissed on the spot for theft, violence, or other serious misconduct, prefer employee_dismissed_for_serious_misconduct_before_10_years_lsl_sa instead.",
        "eg": ["done 8 years here and im resigning, do i get anything for long service",
               "leaving after 7 years with the company, any long service payout",
               "9 years in and quitting, is there a partial long service entitlement",
               "resigning after eight years continuous service, owed anything for long service leave"],
    },
    "employee_dismissed_for_serious_misconduct_before_10_years_lsl_sa": {
        "desc": "An employee with 7-9 years of continuous service was dismissed WITHOUT NOTICE for serious misconduct (theft, violence, fraud, gross insubordination) and is asking whether they still get a pro-rata long service leave payout. This is specifically about the effect of a serious-misconduct dismissal ON THE LONG SERVICE LEAVE PAYOUT — select this over general unfair-dismissal facts when the question is about long service leave specifically, not about challenging the dismissal itself.",
        "eg": ["sacked on the spot for theft after 8 years, do i still get long service leave",
               "fired for punching a coworker after 9 years service, any long service payout left",
               "walked out the door same day for serious misconduct after 7 years, lose my long service leave?",
               "dismissed without notice over a fraud allegation, 8 years in, what happens to my long service entitlement"],
    },
    "driver_asks_whether_breath_or_drug_test_can_be_refused": {
        "desc": "A driver is asking whether they can refuse a police breath test, roadside drug/saliva test, or breath analysis.",
        "eg": ["do i have to blow in the bag if they stop me",
               "police want a mouth swab can i knock it back",
               "whats the penalty for not blowing",
               "can i decline the roadside drug screen",
               "am i obliged to do a breath analysis at the station"],
    },
    "person_asks_whether_they_must_answer_police_questions": {
        "desc": "A person is asking whether they are legally obliged to answer questions from police, or whether they can stay silent.",
        "eg": ["do i have to tell an officer where ive been",
               "whats the right to silence actually mean here",
               "police keep asking me things, must i reply",
               "can i say no comment to everything",
               "what am i legally required to tell an officer"],
    },
    "neighbour_tree_branches_overhang_boundary": {
        "desc": "A neighbour's tree, hedge or branches overhang the boundary onto this person's property and they want to cut or trim them.",
        "eg": ["branches from next door are over my side, can i lop them",
               "the tree on the other side of the fence keeps dropping leaves on me",
               "am i allowed to trim what grows onto my block",
               "roots and limbs coming across the boundary line"],
    },

    # ── Dividing fences (Fences Act 1975 SA) ─────────────────────────────────────
    # Only facts a USER can assert are described. fencing_proposal_deemed_agreed is
    # left undescribed on purpose: it is what BFS CONCLUDES from s.7 when nobody
    # objected in time. Describing it would let the judge assert the conclusion and
    # skip the notice chain that justifies it.
    "fencing_work_done_without_notice_to_neighbour": {
        "desc": "A dividing fence was built, replaced or repaired and the person who did it never served notice of the work on the neighbour beforehand. Select this when the work is already done and the first the neighbour heard of it was the bill, or when the user says they built first and asked for money after.",
        "eg": ["my neighbour put up a new fence without telling me and now wants half",
               "i replaced the fence and sent him an invoice, he says he never agreed",
               "first i knew about it was when the builder turned up",
               "he never gave me any notice and now demands $3000"],
    },
    "fencing_work_started_before_30_day_notice_period_expired": {
        "desc": "Notice of the proposed fencing work was served, but the work began before the neighbour's 30 days to respond had run out.",
        "eg": ["he gave me notice then started building a week later",
               "they didn't wait the month before putting the fence in"],
    },
    "no_cross_notice_served_within_30_days": {
        "desc": "The neighbour was served with a fencing notice and did not object or reply within 30 days.",
        "eg": ["i sent the notice and heard nothing back for over a month",
               "she never responded to the fencing notice at all"],
    },
    "cross_notice_served_within_30_days": {
        "desc": "The neighbour objected to the fencing proposal, or sent counter-proposals, within 30 days of being served.",
        "eg": ["i wrote back objecting to the quote within a fortnight",
               "he sent a cross-notice saying he wanted a cheaper fence"],
    },
    "proponent_did_not_start_work_within_28_days": {
        "desc": "The person who proposed the fencing work became entitled to start it but then did not begin within 28 days.",
        "eg": ["he got the go-ahead two months ago and still hasn't started",
               "nothing has happened since the notice period ended"],
    },
    "fencing_work_discontinued_more_than_28_days": {
        "desc": "Fencing work was started and then left unfinished for more than 28 days.",
        "eg": ["they pulled the old fence down and abandoned it half done",
               "the job has been sitting incomplete for six weeks"],
    },
    "neighbour_refuses_to_contribute_to_dividing_fence": {
        "desc": "The user wants to know the split of liability for a dividing fence — either because their neighbour is refusing to pay a share, or because the neighbour is chasing THE USER for a contribution and the user wants to know if they are on the hook.",
        "eg": ["my neighbour won't chip in for the fence between us",
               "how much of the fence cost does next door have to cover",
               "next door redid our shared fence and is now billing me for part of it",
               "she says she isn't paying anything towards it",
               "am i liable for any of the cost of the boundary fence he put up"],
    },
    "fence_built_better_than_adequate_standard": {
        "desc": "The dividing fence that was built, or is proposed, is of a higher standard or more expensive than an ordinary fence that would do the job — for example a decorative, premium or oversized fence.",
        "eg": ["he put in an expensive rendered wall instead of a normal colorbond fence",
               "i want a fancier fence than the standard one, who pays the difference",
               "they built something way nicer than what was there before"],
    },
    "adjoining_owners_disagree_about_fence_cost_share": {
        "desc": "The neighbours disagree about the proportions in which the cost of the fence should be split between them.",
        "eg": ["he reckons he should only pay a third because of his block size",
               "we can't agree on the split for the fence"],
    },
    "adjoining_owners_disagree_about_fencing_work": {
        "desc": "The neighbours are in dispute about dividing fence work — whether it should happen, what kind of fence, where it goes, or who pays — and the user wants to know how to resolve it.",
        "eg": ["we can't agree about the fence, what do i do now",
               "how do i force my neighbour to sort out the boundary fence",
               "where do i take a fencing dispute"],
    },
    "dividing_fence_damaged_and_urgently_needs_repair": {
        "desc": "The dividing fence has been damaged or destroyed and needs repair urgently — for example blown down in a storm, or leaving a property or animals unsecured.",
        "eg": ["the fence came down in the storm and my dog can get out",
               "a tree fell on the boundary fence and it needs fixing now",
               "half the fence is flattened and the yard is wide open"],
    },
    "dividing_fence_damaged_by_neighbour_wrongful_act": {
        "desc": "The dividing fence was damaged or destroyed by someone's deliberate act, carelessness or breach of duty — for example a neighbour or their contractor drove into it or pulled it down.",
        "eg": ["his excavator smashed our fence",
               "the neighbour ripped the fence out without asking",
               "their tradie reversed into the boundary fence"],
    },
    "fence_damage_caused_by_own_wrongful_act": {
        "desc": "The person seeking a contribution to the fence repair is the one who caused the damage in the first place.",
        "eg": ["i backed into the fence myself and now want him to pay half",
               "my tree fell on it because i never pruned it, do i still split the cost"],
    },
    "fencing_notice_not_served_personally_or_by_registered_post": {
        "desc": "A fencing notice was delivered some way other than in person or by registered post — for example left in the letterbox, emailed, or texted.",
        "eg": ["he just dropped the fence notice in my mailbox",
               "the notice came by email",
               "she texted me about the fencing work"],
    },
    "fencing_notice_not_in_prescribed_form_but_complies_in_substance": {
        "desc": "The fencing notice was not on the official form, but it did set out the work, the cost and the amount sought from the neighbour.",
        "eg": ["it was just a typed letter, not the proper form, but it had all the details",
               "he wrote it himself instead of using the schedule form"],
    },
    "entry_for_fencing_work_without_2_days_notice": {
        "desc": "Someone came onto the neighbouring land to carry out fencing work without giving at least two days written notice first, and it was not an emergency.",
        "eg": ["the fencers walked onto my property with no warning",
               "they came in with a bobcat and i had no notice at all"],
    },
    "adjoining_owner_unknown_after_reasonable_inquiry": {
        "desc": "The user cannot find out who owns the neighbouring land, or where they are, after genuinely trying.",
        "eg": ["the block next door is vacant and i can't track down the owner",
               "nobody knows who owns it, the place has been empty for years"],
    },
    "no_adjoining_owner_of_contiguous_land": {
        "desc": "There is no owner of the neighbouring land at all.",
        "eg": ["there's no owner of the land on the other side of my fence"],
    },
    "less_than_3_years_remaining_on_tenancy_term": {
        "desc": "A landlord wants a tenant to contribute to fencing work, and less than three years of the tenancy term remain.",
        "eg": ["my landlord wants me to pay for the fence and i have 18 months left on the lease"],
    },
    "at_least_3_but_under_6_years_remaining_on_tenancy_term": {
        "desc": "A landlord wants a tenant to contribute to fencing work, and at least three but fewer than six years of the tenancy term remain.",
        "eg": ["there are four years left on my lease and the landlord is billing me for fencing"],
    },
    "at_least_6_but_under_12_years_remaining_on_tenancy_term": {
        "desc": "A landlord wants a tenant to contribute to fencing work, and at least six but fewer than twelve years of the tenancy term remain.",
        "eg": ["i've got eight years to run on the lease and he wants a share of the fence cost"],
    },
    "at_least_12_years_remaining_on_tenancy_term": {
        "desc": "A landlord wants a tenant to contribute to fencing work, and at least twelve years of the tenancy term remain.",
        "eg": ["my lease has fifteen years left and the landlord passed on the whole fencing bill"],
    },
    "adjoining_land_is_crown_or_council_parcel_over_1_hectare": {
        "desc": "The land on the other side of the fence is Crown, government or council land in a single parcel larger than one hectare — for example a reserve or a park.",
        "eg": ["my back fence borders a council reserve, do they have to pay half",
               "the property behind me is a big government paddock"],
    },
    "adjoining_land_is_public_road_or_road_reserve": {
        "desc": "The land on the other side of the fence is a public road or road reserve.",
        "eg": ["my side fence runs along the road reserve, can i claim from the council"],
    },
    "fencing_obligation_claimed_by_long_standing_practice": {
        "desc": "Someone claims the user must build or maintain a particular fence because that is how it has always been done, or because of a long-standing custom or historic arrangement rather than a current agreement.",
        "eg": ["he says the east fence has always been our family's responsibility",
               "they claim it's traditionally been the top block that maintains it",
               "the previous owners always looked after that fence so he says i have to"],
    },
    "neighbour_claims_land_enclosed_by_misplaced_fence": {
        "desc": "A fence is not on the true boundary, and someone claims to own the strip of land it encloses because the fence has been there a long time.",
        "eg": ["the fence is a metre inside my boundary and he reckons that land is his now",
               "can my neighbour claim the land on his side of the wrongly placed fence"],
    },
    "consumer_change_of_mind_refund_requested": {
        "desc": "The customer wants to return a product simply because they changed their mind or no longer want it — the item is not faulty, damaged or misdescribed.",
        "eg": ["nothing wrong with it i just decided against it, refund?",
               "picked the wrong size, are they obliged to take it back",
               "store says no returns unless faulty, is that allowed",
               "decided i dont want it after all, can i get my money"],
    },
    "de_facto_relationship_duration_questioned": {
        "desc": "Someone is asking how long they must live with a partner before the relationship counts as de facto (sometimes called common law).",
        "eg": ["how long till we count as a couple legally",
               "weve been under one roof two years, does that mean anything",
               "whats the cutoff for being classed as partners",
               "when does living together become official in the eyes of the law"],
    },
    "divorce_consent_not_required": {
        "desc": "Someone wants a divorce but their spouse will not agree, consent or sign the papers.",
        "eg": ["husband refuses to agree to it, am i stuck",
               "do both people have to want the split",
               "she wont cooperate with the paperwork",
               "can one person end the marriage on their own"],
    },

    # ── Workers compensation / Return to Work (SA) ─────────────────────────────
    # These descriptions support the 90 unverified Return to Work Act 2014 (SA)
    # edges shipped in August 2026. They make the new cause nodes discoverable by
    # the entailment retrieval layer. Examples are phrased differently from the
    # held-out paraphrase benchmark to avoid memorisation.
    "work_injury_occurred": {
        "desc": "The person has suffered an injury, disease, or psychiatric condition that arose from their South Australian employment. This is the general entry fact for Return to Work Act 2014 (SA) questions.",
        "eg": ["I hurt my back at work", "I got injured on the job", "workplace accident",
               "work-related injury", "I was injured while working", "work has caused my condition"],
    },
    "worker_sustains_injury_at_work": {
        "desc": "The person was injured while working or because of their work. This is a synonym-style entry fact used by several extracted Return to Work Act edges.",
        "eg": ["I did my shoulder lifting stock at work", "I slipped and hurt myself at work",
               "my job caused my condition", "I got injured on shift"],
    },
    "employer_receives_notice_of_injury": {
        "desc": "The employer has been told about the worker's injury by the worker, a doctor, or another person. This triggers the employer's obligation to notify the Return to Work Corporation.",
        "eg": ["I told my boss about the injury", "my employer knows I got hurt",
               "the doctor reported it to my employer", "my supervisor was told about the accident"],
    },
    "notice_given_orally": {
        "desc": "Notice of the injury was given verbally (e.g. by phone or in person) rather than in writing. The person who gave oral notice can be asked to complete a written statement.",
        "eg": ["I told my boss over the phone", "I reported it verbally", "I gave notice in person"],
    },
    "worker_incapacitated_for_work_injury_and_able_to_return": {
        "desc": "The worker has been off work because of a work injury and is now able to return to some kind of suitable employment, but may need modified or lighter duties.",
        "eg": ["I can do light duties now", "my doctor says I can return to modified work",
               "I'm ready to go back but not to my old job", "I need restricted duties"],
    },
    "employer_refuses_suitable_employment": {
        "desc": "The pre-injury employer refuses to provide the worker with suitable employment when the worker is able to return to some kind of work.",
        "eg": ["my employer won't give me light duties", "they refuse to offer modified work",
               "they say there's no suitable job for me"],
    },
    "employer_fails_to_provide_suitable_employment": {
        "desc": "The pre-injury employer has not actually provided suitable employment to the worker who is able to return to modified or restricted work.",
        "eg": ["they haven't given me any suitable duties", "no modified work has been offered",
               "my employer is not providing suitable employment"],
    },
    "tribunal_satisfied_employment_not_unreasonable": {
        "desc": "The South Australian Employment Tribunal is satisfied that providing the worker with suitable employment would not be unreasonable for the employer.",
        "eg": ["the tribunal found the employer could offer suitable work",
               "SAET decided the job offer was not unreasonable",
               "the tribunal ordered suitable employment"],
    },
    "employment_terminated_for_serious_wilful_misconduct": {
        "desc": "The worker's employment was terminated because of serious and wilful misconduct. Under the Return to Work Act, the employer may not need to give 28 days notice in this case.",
        "eg": ["I was sacked for serious misconduct", "terminated for wilful misconduct after my injury",
               "fired for gross misconduct"],
    },
    "monetary_claim_for_wages_or_salary_under_s19": {
        "desc": "The worker is making a monetary claim for wages or salary they believe they are owed under the Return to Work Act 2014 (SA), usually because the employer did not pay them during modified duties or while incapacitated.",
        "eg": ["I want to claim unpaid wages under the Return to Work Act",
               "my employer didn't pay my salary while I was off",
               "can I sue for wages under section 19"],
    },
    "claim_made_after_6_years": {
        "desc": "A monetary claim for wages or salary under section 19A of the Return to Work Act was made more than 6 years after the money became owing, so the claim is out of time.",
        "eg": ["it's been 7 years since the wages were owed", "I only found out 8 years later",
               "the claim is well past 6 years"],
    },
    "claim_under_section_19A_not_made_within_6_years": {
        "desc": "A section 19A monetary claim for wages or salary was NOT made within 6 years after the amount became due, so the claim is statute barred.",
        "eg": ["I missed the 6-year deadline for a wages claim", "the claim was lodged too late",
               "more than 6 years have passed"],
    },
    "injury_from_social_or_sporting_activity": {
        "desc": "The injury happened during a social or sporting activity that the employer did not really require the worker to participate in. This kind of injury generally does not arise from employment for workers compensation purposes.",
        "eg": ["I got hurt at the work Christmas party", "injured playing in the company footy team",
               "slipped at a work social event"],
    },
    "psychiatric_injury_from_designated_action": {
        "desc": "The psychiatric injury is alleged to have been caused by a 'designated action' such as a reasonable management action (e.g. transfer, demotion, performance review, discipline). Such psychiatric injuries generally do not arise from employment.",
        "eg": ["my stress claim is from a disciplinary process",
               "the psychiatric injury came from a performance review",
               "my anxiety was caused by a transfer"],
    },
    "injury_arises_out_of_or_in_course_of_employment": {
        "desc": "The injury happened 'out of' or 'in the course of' employment, which is the basic test for whether an injury arises from employment under the Return to Work Act.",
        "eg": ["the injury happened while I was working", "it occurred in the course of my employment",
               "the injury arose out of my job"],
    },
    "worker_attends_place_for_medical_service": {
        "desc": "The worker attended a place to receive a medical service, obtain a medical report, or for a medical examination connected with their work injury. That attendance is treated as employment for certain purposes.",
        "eg": ["I went for a medical exam for my claim", "attending a doctor's appointment for the injury",
               "medical assessment for workers comp"],
    },
    "journey_between_residence_and_employment": {
        "desc": "The injury happened during a journey between the worker's home and their place of employment. Under the Return to Work Act, this journey injury is taken to arise from employment.",
        "eg": ["I was injured commuting to work", "hurt on the way to work",
               "injury on the journey between home and work"],
    },
    "worker_is_contractor_not_employee": {
        "desc": "The person is engaged as a contractor rather than an employee. Under the Return to Work Act, their average weekly earnings are calculated differently if they are covered.",
        "eg": ["I'm a contractor, how is my compensation calculated",
               "I work as a subcontractor not an employee",
               "I'm self-employed but covered by the Act"],
    },
    "worker_voluntarily_reduces_hours_or_alters_work_reducing_earnings": {
        "desc": "The worker voluntarily reduced their hours or changed their work arrangement (not because of the work injury), and this reduced their earnings. The period before that reduction may be disregarded when calculating average weekly earnings.",
        "eg": ["I cut back to part-time before the injury", "I voluntarily went to fewer hours",
               "my earnings dropped because I chose lighter work"],
    },
    "worker_outside_state_when_injury_occurs": {
        "desc": "The worker was outside South Australia when the injury occurred. This does not prevent them from being entitled to compensation if their employment is connected with SA.",
        "eg": ["I was interstate when I got hurt", "injured while working overseas",
               "the accident happened outside SA"],
    },
}


def humanize(node: str) -> str:
    """Last-resort description from a snake_case node name."""
    return node.replace("_", " ").strip()


class FactLibrary:
    """Loads fact descriptions and pairs them with graph statute context."""

    def __init__(self, cg=None):
        self._cg = cg
        self._sidecar: Dict[str, Dict] = {}
        if os.path.exists(_SIDECAR_PATH):
            try:
                self._sidecar = json.load(open(_SIDECAR_PATH))
            except (json.JSONDecodeError, OSError):
                self._sidecar = {}
        # Harvested keyword phrases (from harvest_keyword_data.py). Used ONLY as
        # retrieval anchors — never as verifier grounding, since domain-level
        # phrases can be broad. Curated `eg` remains the safe grounding source.
        self._harvested: Dict[str, List[str]] = {}
        if os.path.exists(_EXAMPLES_PATH):
            try:
                self._harvested = json.load(open(_EXAMPLES_PATH))
            except (json.JSONDecodeError, OSError):
                self._harvested = {}
        # Cache statute source per cause-node from the graph, if provided.
        self._statute: Dict[str, str] = {}
        if cg is not None:
            for u, _v, data in cg.graph.edges(data=True):
                if u not in self._statute:
                    src = data.get("source") or data.get("statute") or ""
                    if src:
                        self._statute[u] = src

    def describe(self, node: str) -> str:
        """Return the best available plain-English description for a fact node."""
        if node in FACT_DESCRIPTIONS:
            return str(FACT_DESCRIPTIONS[node]["desc"])
        if node in self._sidecar and self._sidecar[node].get("desc"):
            return str(self._sidecar[node]["desc"])
        return humanize(node)

    def examples(self, node: str) -> List[str]:
        if node in FACT_DESCRIPTIONS:
            return list(FACT_DESCRIPTIONS[node].get("eg", []))  # type: ignore[arg-type]
        if node in self._sidecar:
            return list(self._sidecar[node].get("eg", []))
        return []

    def statute(self, node: str) -> str:
        return self._statute.get(node, "")

    def entry(self, node: str) -> Dict[str, object]:
        """Full record for a fact node — used to build the entailment prompt and
        the retrieval corpus."""
        return {
            "fact": node,
            "desc": self.describe(node),
            "eg": self.examples(node),
            "statute": self.statute(node),
        }

    def grounding_phrases(self, node: str) -> List[str]:
        """Clean, specific phrases safe to use as evidence grounding in the verifier.
        Curated examples only — NOT the broad harvested keyword phrases."""
        return self.examples(node)

    def retrieval_text(self, node: str) -> str:
        """A single string used to embed the fact for semantic retrieval. Includes
        harvested keyword phrases — the domain data mined from the old keyword pass —
        so retrieval inherits everything the keyword system ever learned."""
        parts = [self.describe(node)] + self.examples(node) + self._harvested.get(node, [])
        return " ".join(parts)

    def coverage(self, nodes: List[str]) -> Dict[str, int]:
        """How many of the given nodes have a real (curated/sidecar) description
        vs. a bare humanized fallback — a maintenance signal."""
        curated = sum(1 for n in nodes if n in FACT_DESCRIPTIONS or n in self._sidecar)
        return {"curated": curated, "fallback": len(nodes) - curated, "total": len(nodes)}
