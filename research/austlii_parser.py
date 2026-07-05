"""Statute-to-graph pipeline with human-in-the-loop review.

Usage:
  python3 austlii_parser.py                        # interactive: paste URL or text
  python3 austlii_parser.py --url <url>            # fetch from URL directly
  python3 austlii_parser.py --file statute.txt     # read from local file

Pipeline:
  1. Fetch / read statute text
  2. LLM extracts candidate causal edges (if/then rules) as JSON
  3. YOU review each edge: [y] approve  [n] skip  [e] edit  [q] quit
  4. Approved edges are appended to seed.py automatically

Works locally with Ollama (qwen2.5-coder:7b) or with ANTHROPIC_API_KEY set.
"""

import json
import os
import re
import sys
import textwrap
from datetime import date
from typing import Any, Dict, List, Optional


# ── LLM backend ───────────────────────────────────────────────────────────────

OLLAMA_URL = "http://localhost:11434/api/generate"
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "qwen2.5-coder:7b")

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

try:
    import anthropic as _anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False


def _call_llm(prompt: str, timeout: int = 120) -> Optional[str]:
    if ANTHROPIC_API_KEY and ANTHROPIC_AVAILABLE:
        try:
            client = _anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
            msg = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=4096,
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text
        except Exception as e:
            print(f"[parser] Anthropic error: {e}")
            return None

    if not REQUESTS_AVAILABLE:
        print("[parser] requests not installed.")
        return None
    try:
        resp = requests.post(OLLAMA_URL, json={
            "model": DEFAULT_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"num_ctx": 8192, "temperature": 0.1},
        }, timeout=timeout)
        resp.raise_for_status()
        return resp.json().get("response", "")
    except Exception as e:
        print(f"[parser] Ollama error: {e}")
        return None


# ── Statute fetching ──────────────────────────────────────────────────────────

def _strip_html(html: str) -> str:
    text = re.sub(r"<style[^>]*>.*?</style>", " ", html, flags=re.DOTALL)
    text = re.sub(r"<script[^>]*>.*?</script>", " ", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"\s{3,}", "\n\n", text)
    return text.strip()


def fetch_url(url: str) -> Optional[str]:
    """Fetch a URL and return cleaned plain text."""
    if not REQUESTS_AVAILABLE:
        print("[parser] pip install requests")
        return None
    try:
        headers = {"User-Agent": "CGLA-Legal/1.0 (legal research; contact hedrick.miles@gmail.com)"}
        resp = requests.get(url, timeout=20, headers=headers)
        resp.raise_for_status()
        ct = resp.headers.get("Content-Type", "")
        if "html" in ct:
            return _strip_html(resp.text)
        return resp.text
    except Exception as e:
        print(f"[parser] Fetch failed: {e}")
        return None


# ── Edge extraction ───────────────────────────────────────────────────────────

EXTRACTION_PROMPT = """You are a legal knowledge extractor. Your job is to read statute text and extract every IF/THEN causal rule as a structured edge.

For each rule you find:
- "cause": the triggering fact or condition (snake_case noun phrase, e.g. "notice_not_in_writing")
- "effect": the legal outcome (snake_case noun phrase, e.g. "notice_invalid")
- "source": exact Act + section (e.g. "Residential Tenancies Act 1995 (SA) s.80(2)")
- "jurisdiction": "SA", "federal", "VIC", etc.
- "confidence": 0.7-1.0 (how directly the statute states this rule)
- "valid_from": ISO date the section commenced (null if unknown)
- "valid_until": ISO date if repealed (null if current)

Rules for extraction:
1. Only extract rules that are DIRECTLY stated in the text — no inference
2. Use precise snake_case: "employer_has_fewer_than_15_employees" not "small_employer"
3. Outcomes should end with a recognisable suffix: _invalid, _valid, _eligible, _ineligible,
   _unlawful, _entitled, _denied, _breach, _void, _barred, _owed, _granted, _immediately,
   _out_of_time, _right_exists, _excluded_from_home, _offence_committed, _remedy, _refund
4. One edge per if/then rule — don't bundle multiple rules into one edge
5. If a rule has TWO required conditions (A AND B → C), list it as two separate edges
   both pointing to the same effect

Return ONLY a JSON array. No explanation before or after.

STATUTE TEXT:
{text}

JSON array of edges:"""


def extract_edges(text: str) -> List[Dict]:
    """Send statute text to LLM and parse returned edges."""
    # Chunk if very long — LLM context limit
    chunks = [text[i:i+4000] for i in range(0, min(len(text), 16000), 4000)]
    all_edges = []
    for i, chunk in enumerate(chunks):
        if len(chunks) > 1:
            print(f"  [parser] Extracting chunk {i+1}/{len(chunks)}...")
        prompt = EXTRACTION_PROMPT.format(text=chunk)
        response = _call_llm(prompt)
        if not response:
            continue
        start = response.find("[")
        end   = response.rfind("]") + 1
        if start < 0 or end <= start:
            continue
        try:
            raw = json.loads(response[start:end])
        except json.JSONDecodeError:
            print("  [parser] JSON parse error — skipping chunk")
            continue
        for edge in raw:
            cause  = str(edge.get("cause",  "")).strip().lower().replace(" ", "_").replace("-", "_")
            effect = str(edge.get("effect", "")).strip().lower().replace(" ", "_").replace("-", "_")
            if not cause or not effect:
                continue
            all_edges.append({
                "cause":        cause,
                "effect":       effect,
                "source":       edge.get("source", ""),
                "jurisdiction": edge.get("jurisdiction", "SA"),
                "confidence":   float(edge.get("confidence", 0.75)),
                "valid_from":   edge.get("valid_from"),
                "valid_until":  edge.get("valid_until"),
                "provenance":   "statute_parsed",
            })
    return all_edges


# ── Human review ─────────────────────────────────────────────────────────────

ANSI_GREEN  = "\033[92m"
ANSI_RED    = "\033[91m"
ANSI_YELLOW = "\033[93m"
ANSI_DIM    = "\033[2m"
ANSI_BOLD   = "\033[1m"
ANSI_RESET  = "\033[0m"


def _print_edge(idx: int, total: int, edge: Dict) -> None:
    print()
    print(f"{ANSI_BOLD}Edge {idx}/{total}{ANSI_RESET}")
    print(f"  {ANSI_GREEN}{edge['cause']}{ANSI_RESET}  →  {ANSI_YELLOW}{edge['effect']}{ANSI_RESET}")
    print(f"  {ANSI_DIM}Source:       {edge.get('source','')}{ANSI_RESET}")
    print(f"  {ANSI_DIM}Jurisdiction: {edge.get('jurisdiction','SA')}  "
          f"Confidence: {edge.get('confidence',0):.0%}  "
          f"From: {edge.get('valid_from') or 'unknown'}{ANSI_RESET}")
    print(f"  {ANSI_DIM}[y] approve  [n] skip  [e] edit cause/effect  [q] quit{ANSI_RESET}")


def review_edges(edges: List[Dict]) -> List[Dict]:
    """Interactive review. Returns approved edges."""
    approved = []
    total = len(edges)
    i = 0
    while i < total:
        edge = dict(edges[i])
        _print_edge(i + 1, total, edge)
        try:
            key = input("  > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n[parser] Interrupted.")
            break

        if key == "q":
            print("[parser] Stopping review early.")
            break
        elif key == "y":
            approved.append(edge)
            print(f"  {ANSI_GREEN}✓ Approved{ANSI_RESET}")
            i += 1
        elif key == "n":
            print(f"  {ANSI_RED}✗ Skipped{ANSI_RESET}")
            i += 1
        elif key == "e":
            new_cause = input(f"  cause [{edge['cause']}]: ").strip()
            new_effect = input(f"  effect [{edge['effect']}]: ").strip()
            new_source = input(f"  source [{edge.get('source','')}]: ").strip()
            if new_cause:  edge["cause"]  = new_cause.lower().replace(" ", "_")
            if new_effect: edge["effect"] = new_effect.lower().replace(" ", "_")
            if new_source: edge["source"] = new_source
            approved.append(edge)
            print(f"  {ANSI_GREEN}✓ Approved (edited){ANSI_RESET}")
            i += 1
        else:
            print("  [y/n/e/q]")

    return approved


# ── Write to seed.py ──────────────────────────────────────────────────────────

SEED_PATH = os.path.join(os.path.dirname(__file__), "seed.py")


def _edge_to_python(edge: Dict) -> str:
    conf   = edge.get("confidence", 0.75)
    vf     = f'"{edge["valid_from"]}"' if edge.get("valid_from")  else "None"
    vu     = f'"{edge["valid_until"]}"' if edge.get("valid_until") else "None"
    jur    = edge.get("jurisdiction", "SA")
    source = edge.get("source", "").replace('"', "'")
    return (
        f'    {{"cause": "{edge["cause"]}", "effect": "{edge["effect"]}", '
        f'"condition": "{jur.lower()}", '
        f'"confidence": {conf:.2f}, "provenance": "prior_knowledge", '
        f'"source": "{source}", '
        f'"jurisdiction": "{jur}", '
        f'"valid_from": {vf}, "valid_until": {vu}}},'
    )


def append_to_seed(approved: List[Dict]) -> int:
    """Append approved edges to seed.py's prior list and return count added."""
    with open(SEED_PATH, "r") as f:
        content = f.read()

    # seed.py ends the list with:  \n    ]\n
    # We insert just before the closing bracket of the return list
    insert_marker = "\n    ]"
    last_idx = content.rfind(insert_marker)
    if last_idx < 0:
        print("[parser] Could not find insertion point in seed.py")
        return 0

    today = date.today().isoformat()
    block = f"\n        # ── Statute-parsed edges — approved {today} ──\n"
    for edge in approved:
        block += "    " + _edge_to_python(edge) + "\n"

    new_content = content[:last_idx] + block + content[last_idx:]
    with open(SEED_PATH, "w") as f:
        f.write(new_content)

    return len(approved)


# ── Staging file (alternative to seed.py) ────────────────────────────────────

def save_to_staging(approved: List[Dict], path: str) -> None:
    """Save approved edges as JSON for later review before committing to seed.py."""
    existing = []
    if os.path.exists(path):
        with open(path) as f:
            try:
                existing = json.load(f)
            except Exception:
                pass
    existing.extend(approved)
    with open(path, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"[parser] Saved {len(approved)} edges to {path}")


# ── Main CLI ──────────────────────────────────────────────────────────────────

def _banner():
    print(f"""
{ANSI_BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CGLA-Legal — Statute Parser  (human-in-the-loop edge extraction)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{ANSI_RESET}
LLM backend: {"Anthropic API (Claude Haiku)" if ANTHROPIC_API_KEY else f"Ollama ({DEFAULT_MODEL})"}
""")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Statute-to-graph edge extractor")
    parser.add_argument("--url",  help="URL to fetch statute text from")
    parser.add_argument("--file", help="Local .txt file with statute text")
    parser.add_argument("--staging", help="Save to JSON staging file instead of seed.py directly",
                        metavar="PATH")
    parser.add_argument("--no-review", action="store_true",
                        help="Skip human review (auto-approve all extracted edges)")
    args = parser.parse_args()

    _banner()

    # ── Get statute text ──────────────────────────────────────
    text = None

    if args.url:
        print(f"Fetching: {args.url}")
        text = fetch_url(args.url)
        if not text:
            sys.exit(1)
        print(f"Fetched {len(text):,} characters.\n")

    elif args.file:
        with open(args.file) as f:
            text = f.read()
        print(f"Loaded {len(text):,} characters from {args.file}\n")

    else:
        print("Paste statute text below, then press Enter twice and type END on its own line:")
        lines = []
        while True:
            try:
                line = input()
            except EOFError:
                break
            if line.strip() == "END":
                break
            lines.append(line)
        text = "\n".join(lines).strip()
        if not text:
            print("No text provided. Exiting.")
            sys.exit(0)
        print(f"\nGot {len(text):,} characters.\n")

    # ── Extract edges ─────────────────────────────────────────
    print("Extracting edges via LLM...")
    edges = extract_edges(text)

    if not edges:
        print("No edges extracted. The LLM may have found no clear if/then rules.")
        sys.exit(0)

    print(f"\nExtracted {len(edges)} candidate edges.")

    # ── Review ────────────────────────────────────────────────
    if args.no_review:
        approved = edges
        print(f"Auto-approving all {len(approved)} edges (--no-review).")
    else:
        print(f"\nReview each edge. [y] approve  [n] skip  [e] edit  [q] quit early\n")
        approved = review_edges(edges)

    if not approved:
        print("\nNothing approved. seed.py unchanged.")
        sys.exit(0)

    # ── Write ─────────────────────────────────────────────────
    print(f"\n{ANSI_BOLD}{len(approved)} edges approved.{ANSI_RESET}")

    if args.staging:
        save_to_staging(approved, args.staging)
    else:
        n = append_to_seed(approved)
        print(f"{ANSI_GREEN}✓ Appended {n} edges to seed.py{ANSI_RESET}")
        print()
        print("Next steps:")
        print("  python3 main.py --fresh --trials 2000   # retrain with new edges")
        print("  python3 main.py                          # continue training")

    # ── Preview ───────────────────────────────────────────────
    print(f"\n{ANSI_DIM}Approved edges:{ANSI_RESET}")
    for e in approved:
        print(f"  {ANSI_DIM}{e['cause']} → {e['effect']}  [{e.get('source','')}]{ANSI_RESET}")


if __name__ == "__main__":
    main()
