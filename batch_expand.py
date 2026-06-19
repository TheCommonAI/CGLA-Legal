"""Batch statute expansion — runs extraction on 6 new domains, writes to seed.py.

Run with:  python3 batch_expand.py
"""

import json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from austlii_parser import extract_edges, append_to_seed, save_to_staging

STATUTE_BLOCKS = [

    # ══════════════════════════════════════════════════════════════════════════
    # WORKERS COMPENSATION — Return to Work Act 2014 (SA)
    # ══════════════════════════════════════════════════════════════════════════
    {
        "domain": "workers_compensation_sa",
        "text": """
Return to Work Act 2014 (SA)

s.7 — Worker definition
A worker is a natural person who has entered into a contract of service with an employer,
whether express or implied, oral or in writing. An independent contractor is not a worker.

s.18 — Entitlement to compensation
A worker is entitled to compensation under this Act if the worker suffers a work injury.
A work injury is a physical or mental injury (including disease) arising out of or in the course
of employment.

s.32 — Weekly payments
A worker who is incapacitated for work as a result of a work injury is entitled to weekly
payments of compensation. Weekly payments are calculated as a percentage of the worker's
pre-injury average weekly earnings.

s.33 — Cessation of weekly payments
Weekly payments cease after 2 years from the date of the incapacity unless the worker
has a significant disability (at least 30% whole person impairment).

s.58 — Seriously injured worker
A worker is a seriously injured worker if the worker has a whole person impairment of
30% or more. A seriously injured worker is entitled to ongoing weekly payments and
medical expenses without limit.

s.56 — Medical expenses
A worker with a work injury is entitled to reasonable medical expenses reasonably incurred
as a result of the work injury. Medical expenses for a worker who is not a seriously injured
worker are capped at a prescribed amount.

s.54 — Employer duty to notify
An employer must notify the Corporation within 5 business days of becoming aware of a
work injury if the worker has been incapacitated for work for at least 1 day.

s.65 — Return to work obligations
A worker has a duty to make reasonable efforts to return to work. An employer has a duty
to provide suitable employment for an injured worker. Failure to comply with return to
work obligations may result in reduction or cessation of compensation.

s.79 — Redemption
A seriously injured worker cannot redeem their entitlement to weekly payments.
A non-seriously injured worker may enter into a redemption agreement to receive a lump sum
in full and final settlement of weekly payment entitlements.
        """,
    },

    # ══════════════════════════════════════════════════════════════════════════
    # DISCRIMINATION — Equal Opportunity Act 1984 (SA)
    # ══════════════════════════════════════════════════════════════════════════
    {
        "domain": "equal_opportunity_sa",
        "text": """
Equal Opportunity Act 1984 (SA)

s.29 — Direct discrimination
Direct discrimination occurs when a person treats another person less favourably than
they would treat a person without a protected attribute in the same or similar circumstances.
Protected attributes include sex, race, disability, age, pregnancy, religion, sexual orientation.

s.30 — Indirect discrimination
Indirect discrimination occurs when a person imposes a condition or requirement that a
person with a protected attribute cannot comply with and which is not reasonable.

s.31 — Sexual harassment
Sexual harassment is unwelcome conduct of a sexual nature that a reasonable person would
anticipate would offend, humiliate or intimidate the person. Sexual harassment is unlawful
in employment and in the provision of goods and services.

s.85B — Victimisation
It is unlawful to victimise a person who has made or intends to make a complaint under
this Act. Victimisation includes dismissal, demotion, or other adverse treatment.

s.93 — Complaint to Commissioner
A person who believes they have been discriminated against may lodge a complaint with the
Equal Opportunity Commissioner within 12 months of the act of discrimination.

s.94 — Conciliation
The Commissioner must attempt to conciliate the complaint. If conciliation fails, the matter
may be referred to the South Australian Employment Tribunal.

s.32 — Disability discrimination
Discrimination on the ground of disability includes refusing to make reasonable adjustments
for a person with a disability. An employer must make reasonable adjustments unless they
would cause unjustifiable hardship.

s.85 — Employer liability
An employer is vicariously liable for discrimination or sexual harassment by an employee
in the course of employment unless the employer took all reasonable steps to prevent it.
        """,
    },

    # ══════════════════════════════════════════════════════════════════════════
    # WILLS & ESTATES — Wills Act 1936 (SA) + Administration and Probate Act 1919 (SA)
    # ══════════════════════════════════════════════════════════════════════════
    {
        "domain": "wills_estates_sa",
        "text": """
Wills Act 1936 (SA)

s.7 — Testamentary capacity
A person must be at least 18 years of age to make a will, unless they are or have been
married. A person lacks testamentary capacity if they do not understand the nature of a will,
the extent of their property, or the claims of persons who might expect to benefit.

s.8 — Formal requirements
A will is not valid unless it is in writing, signed by the testator, and the signature is
made or acknowledged in the presence of two or more witnesses present at the same time.
A will that does not comply with these requirements is invalid.

s.12 — Revocation by marriage
A will is revoked by the subsequent marriage of the testator unless the will was made
in contemplation of that marriage.

s.20B — Family provision
If a testator fails to make adequate provision for the proper maintenance, education or
advancement in life of a person (spouse, domestic partner, child, or person maintained
by the testator), that person may apply to the court for provision out of the estate.
An application must be made within 6 months of the grant of probate.

Administration and Probate Act 1919 (SA)

s.72 — Intestacy rules
If a person dies without a valid will (intestate), their estate is distributed according
to the rules of intestacy. The spouse or domestic partner receives the first $100,000 plus
statutory interest plus half the residue. The remainder is divided equally among children.

s.8 — Probate required
A personal representative cannot deal with the estate assets without a grant of probate or
letters of administration. A grant of probate confirms the executor's authority to administer the estate.
        """,
    },

    # ══════════════════════════════════════════════════════════════════════════
    # COMMERCIAL LEASES — Retail and Commercial Leases Act 1995 (SA)
    # ══════════════════════════════════════════════════════════════════════════
    {
        "domain": "commercial_leases_sa",
        "text": """
Retail and Commercial Leases Act 1995 (SA)

s.12 — Disclosure statement
A landlord must give a prospective retail tenant a disclosure statement at least 7 days
before the lease is entered into. A disclosure statement that is not given or is materially
incomplete gives the tenant the right to terminate the lease within 6 months.

s.20 — Rent reviews
Rent for a retail shop lease may only be reviewed in accordance with the method specified
in the lease. A rent review that is not in accordance with the lease is of no effect.
A CPI-linked rent review cannot result in a decrease in rent.

s.22 — Outgoings
A landlord may only recover outgoings from a tenant if the lease specifies the outgoings
payable and a reasonable estimate of the outgoings is included in the disclosure statement.

s.31 — Assignment
A tenant may assign a retail shop lease with the consent of the landlord. The landlord
must not unreasonably withhold consent to an assignment. If the landlord withholds consent
unreasonably, the tenant may assign without consent.

s.49 — Dispute resolution
A dispute about a retail shop lease must be referred to the Small Business Commissioner
before proceedings can be commenced in a court or tribunal.

s.74 — Key money prohibited
A landlord must not require or accept key money (payment for grant or renewal of lease)
as a condition of entering into a retail shop lease. Acceptance of key money is unlawful.
        """,
    },

    # ══════════════════════════════════════════════════════════════════════════
    # SOCIAL SECURITY — Social Security Act 1991 (Cth) (key provisions)
    # ══════════════════════════════════════════════════════════════════════════
    {
        "domain": "social_security_federal",
        "text": """
Social Security Act 1991 (Cth)

JobSeeker Payment (s.593)
A person is qualified for JobSeeker Payment if they are between 22 years and Age Pension age,
are unemployed, satisfy the activity test (mutual obligation requirements), and satisfy the
income and assets tests.

s.593(1)(d) — Activity test
A JobSeeker recipient must be actively seeking work, be willing to undertake approved
activities, and must not have voluntarily left their job without good reason. Failure to
comply with the activity test results in suspension or cancellation of payment.

s.1067 — Income test
A person is not qualified for JobSeeker if their income from employment and other sources
exceeds the income free area. For a single person, the income free area is approximately
$150 per fortnight. Income above this amount reduces the payment by 50 cents per dollar.

s.23(1) — Age Pension qualification
A person qualifies for Age Pension if they have reached Age Pension age (currently 67 years
for both men and women) and have been an Australian resident for at least 10 years,
including a continuous period of at least 5 years.

s.1064 — Assets test
A person is not qualified for Age Pension if the value of their assets (excluding the
family home) exceeds the assets limit. Single homeowners are disqualified above approximately
$280,000 in assets. Single non-homeowners are disqualified above approximately $504,000.

s.66A — Debt recovery
If a person receives a social security payment they were not entitled to, Centrelink may
raise a debt. Centrelink may recover the debt by deducting it from future payments.
A person may apply for a review of a debt decision within 13 weeks of notification.

s.80 — Review rights
A person adversely affected by a Centrelink decision may request an internal review.
If the person is still aggrieved after internal review, they may appeal to the Administrative
Appeals Tribunal (AAT) within 13 weeks of the internal review decision.
        """,
    },

    # ══════════════════════════════════════════════════════════════════════════
    # CRIMINAL LAW BASICS — Criminal Law Consolidation Act 1935 (SA)
    # ══════════════════════════════════════════════════════════════════════════
    {
        "domain": "criminal_law_sa",
        "text": """
Criminal Law Consolidation Act 1935 (SA)

s.20 — Common assault
A person commits common assault if they apply force to another person without consent,
or intentionally or recklessly cause another person to apprehend immediate and unlawful force.
Common assault is punishable by up to 2 years imprisonment.

s.23 — Assault causing harm
A person commits assault causing harm if they assault another person and cause harm to that
person. Harm means physical or mental harm that is not trivial. Assault causing harm is
punishable by up to 5 years imprisonment.

s.24 — Serious harm
A person who causes serious harm to another person is guilty of an offence punishable by
up to 15 years imprisonment. Serious harm includes loss of a limb, serious disfigurement,
or harm that endangers life.

s.21 — Consent
An act is not an assault if the person consented to it and the harm caused was not of a
degree that consent cannot make lawful. Consent to minor force is a complete defence to
a charge of common assault.

s.134 — Theft
A person steals if they dishonestly take property belonging to another person with the
intention of permanently depriving the other person of it. Theft is punishable by up to
10 years imprisonment.

s.170A — Aggravated offence
An offence is aggravated if it is committed in circumstances of aggravation, including
the victim being a police officer, emergency worker, or the offence being racially motivated.
An aggravated offence carries a higher maximum penalty.

s.267 — Self-defence
A person is not criminally responsible for an act done in self-defence if the person
believed the act was necessary to defend themselves or another person from unlawful violence
and the act was a reasonable response to the threat. The burden of disproving self-defence
is on the prosecution.

s.336 — Bail
A person charged with an offence is entitled to apply for bail. Bail must be granted unless
the court is satisfied there is an unacceptable risk the person will fail to appear, commit
further offences, endanger safety, or interfere with witnesses.
        """,
    },

]


def run_batch():
    print("=" * 70)
    print("CGLA-Legal — Batch Statute Expansion")
    print("=" * 70)
    print(f"Domains: {len(STATUTE_BLOCKS)}")
    print()

    all_approved = []
    domain_counts = {}

    for block in STATUTE_BLOCKS:
        domain = block["domain"]
        text   = block["text"]
        print(f"[{domain}] Extracting...")
        edges = extract_edges(text)
        # Auto-approve edges with confidence >= 0.75
        good = [e for e in edges if e.get("confidence", 0) >= 0.75]
        print(f"  → {len(edges)} extracted, {len(good)} high-confidence kept")
        for e in good:
            print(f"     {e['cause']} → {e['effect']}")
        all_approved.extend(good)
        domain_counts[domain] = len(good)
        print()

    print(f"Total edges to add: {len(all_approved)}")
    print()

    if not all_approved:
        print("Nothing extracted. Check Ollama is running.")
        return

    # Write to seed.py
    n = append_to_seed(all_approved)
    print(f"✓ Appended {n} edges to seed.py")
    print()
    for domain, count in domain_counts.items():
        print(f"  {domain}: {count} edges")


if __name__ == "__main__":
    run_batch()
