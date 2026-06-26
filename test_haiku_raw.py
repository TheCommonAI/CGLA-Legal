"""Test Claude Haiku directly (no graph) vs the graph system.

Usage:
    OPENROUTER_API_KEY=<key> python3 test_haiku_raw.py
    OPENROUTER_API_KEY=<key> python3 test_haiku_raw.py --ids E003,W003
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

PROMPT_TEMPLATE = """\
You are a legal information assistant for South Australia and Australia.
A user asks: "{question}"

In one sentence, what is the most important legal right or outcome for this person?
Be concrete: name the specific right, claim, or outcome (e.g. "You can lodge an unfair dismissal claim", "You are entitled to a refund", "This is outside the scope of SA/federal law we cover").
"""

def call_haiku(question: str) -> str:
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
            "model": HAIKU_MODEL,
            "messages": [{"role": "user", "content": PROMPT_TEMPLATE.format(question=question)}],
            "temperature": 0.1,
            "max_tokens": 256,
        },
        timeout=30,
    )
    if not resp.ok:
        return f"ERROR {resp.status_code}: {resp.text[:200]}"
    return resp.json()["choices"][0]["message"]["content"].strip()


def load_benchmark(path: str) -> list:
    raw = open(path).read()
    cleaned = re.sub(r'\s*//[^\n]*', '', raw)
    return json.loads(cleaned)


GREEN = "\033[32m"
YELLOW = "\033[33m"
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", help="Comma-separated IDs to test (e.g. E003,W003)")
    parser.add_argument("--domain", help="Filter by domain substring")
    args = parser.parse_args()

    if not OPENROUTER_API_KEY:
        print("ERROR: set OPENROUTER_API_KEY first")
        print("  export OPENROUTER_API_KEY=sk-or-v1-...")
        sys.exit(1)

    benchmark_path = os.path.join(os.path.dirname(__file__), "benchmark.json")
    items = load_benchmark(benchmark_path)

    if args.ids:
        wanted = {x.strip().upper() for x in args.ids.split(",")}
        items = [i for i in items if i["id"].upper() in wanted]
    if args.domain:
        items = [i for i in items if args.domain.lower() in i["domain"].lower()]

    print(f"\n{BOLD}  Haiku raw test — {len(items)} questions (no graph){RESET}")
    print(f"  Model: {HAIKU_MODEL}\n")

    for item in items:
        t0 = time.time()
        answer = call_haiku(item["question"])
        ms = int((time.time() - t0) * 1000)
        print(f"{DIM}[{item['id']}]{RESET} {item['question'][:70]}")
        print(f"  {YELLOW}Graph outcome:{RESET} {item['expected_outcome']}")
        print(f"  {GREEN}Haiku says:{RESET}   {answer}")
        print(f"  {DIM}({ms}ms){RESET}\n")


if __name__ == "__main__":
    main()
