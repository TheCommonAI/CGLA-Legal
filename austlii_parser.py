"""AustLII / legislation.gov.au statute parser.

Fetches statute text from public legal sources and uses Qwen (via Ollama)
to extract structured causal edges in if/then form.

Pipeline:
  1. Fetch statute section text (legislation.gov.au or AustLII)
  2. Send to Qwen with a structured extraction prompt
  3. Parse Qwen's JSON output into LegalCausalGraph-compatible edge dicts
  4. Return edges ready for CausalGraph.seed()

No training data required — we parse statute text into structured causal edges.
That is a much simpler pipeline than training an LLM on legal text.
"""

import json
import re
import time
from typing import Any, Dict, List, Optional

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


QWEN_OLLAMA_URL = "http://localhost:11434/api/generate"

EXTRACTION_PROMPT = """You are a legal knowledge extractor. Read the following statute text and extract all causal relationships as structured JSON.

Each causal relationship should follow an if/then structure from the statute. Extract them as edges:
- "cause": the legal fact or condition (snake_case, e.g. "notice_not_in_writing")
- "effect": the legal outcome or consequence (snake_case, e.g. "notice_invalid")
- "condition": the legal context this applies in (snake_case, e.g. "residential_tenancy_sa")
- "confidence": your confidence this is a direct causal rule (0.0-1.0)
- "source": the exact section reference (e.g. "Residential Tenancies Act 1995 (SA) s.80")
- "jurisdiction": "SA" or "federal" or "VIC" etc.
- "valid_from": ISO date when this rule commenced (if known, else null)
- "valid_until": ISO date when repealed (null if still current)

Return ONLY a JSON array of edge objects. No explanation.

STATUTE TEXT:
{statute_text}

JSON:"""


def _call_qwen(prompt: str, model: str = "qwen2.5:7b", timeout: int = 60) -> Optional[str]:
    """Call Qwen via Ollama and return the response text."""
    if not REQUESTS_AVAILABLE:
        print("[austlii_parser] requests not installed. Run: pip install requests")
        return None
    try:
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_ctx": 4096, "temperature": 0.1},
        }
        resp = requests.post(QWEN_OLLAMA_URL, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json().get("response", "")
    except Exception as e:
        print(f"[austlii_parser] Qwen call failed: {e}")
        return None


def _parse_edges_from_response(response: str) -> List[Dict]:
    """Extract JSON array from Qwen's response."""
    # Find the JSON array
    start = response.find("[")
    end = response.rfind("]") + 1
    if start < 0 or end <= start:
        return []
    try:
        edges = json.loads(response[start:end])
        # Normalise fields
        result = []
        for edge in edges:
            if not edge.get("cause") or not edge.get("effect"):
                continue
            result.append({
                "cause": str(edge.get("cause", "")).strip().lower().replace(" ", "_"),
                "effect": str(edge.get("effect", "")).strip().lower().replace(" ", "_"),
                "condition": edge.get("condition"),
                "confidence": float(edge.get("confidence", 0.5)),
                "provenance": "statute_parsed",
                "source": edge.get("source", ""),
                "jurisdiction": edge.get("jurisdiction", "SA"),
                "valid_from": edge.get("valid_from"),
                "valid_until": edge.get("valid_until"),
            })
        return result
    except json.JSONDecodeError:
        return []


def extract_edges_from_statute_text(
    statute_text: str,
    model: str = "qwen2.5:7b",
) -> List[Dict]:
    """Extract causal edges from raw statute text using Qwen.

    Args:
        statute_text: The full text of a statute section or subsection.
        model: Ollama model name to use.

    Returns:
        List of edge dicts ready for LegalCausalGraph.seed().
    """
    prompt = EXTRACTION_PROMPT.format(statute_text=statute_text[:3000])
    response = _call_qwen(prompt, model=model)
    if not response:
        return []
    return _parse_edges_from_response(response)


def fetch_legislation_gov_au(act_id: str, section: str) -> Optional[str]:
    """Fetch statute text from legislation.gov.au (Australian federal law).

    Args:
        act_id: The Act identifier used in the URL (e.g. "C2009A00028" for FWA 2009).
        section: Section number to fetch (e.g. "382").

    Returns:
        Plain text of the section, or None if fetch fails.

    Note: legislation.gov.au provides machine-readable HTML. We strip tags.
    """
    if not REQUESTS_AVAILABLE:
        return None
    # legislation.gov.au public API — no auth required
    url = f"https://www.legislation.gov.au/Details/{act_id}/Html/Text"
    try:
        resp = requests.get(url, timeout=15, headers={"User-Agent": "CGLA-Legal/0.2 research"})
        resp.raise_for_status()
        text = resp.text
        # Find the section (very rough — works for plain text export)
        pattern = rf"(?s)(\b{re.escape(section)}\b.{{0,3000}})"
        match = re.search(pattern, text)
        if match:
            # Strip HTML tags
            raw = re.sub(r"<[^>]+>", " ", match.group(1))
            raw = re.sub(r"\s+", " ", raw).strip()
            return raw[:3000]
        return None
    except Exception as e:
        print(f"[austlii_parser] legislation.gov.au fetch failed: {e}")
        return None


def parse_statute_batch(
    statute_texts: List[Dict[str, str]],
    model: str = "qwen2.5:7b",
    delay_s: float = 1.0,
) -> List[Dict]:
    """Extract edges from a batch of statute sections.

    Args:
        statute_texts: List of dicts with 'text' and optional 'source_hint'.
        model: Ollama model name.
        delay_s: Delay between Qwen calls to avoid overloading local inference.

    Returns:
        Combined list of edges from all sections.
    """
    all_edges = []
    for i, item in enumerate(statute_texts):
        text = item.get("text", "")
        if not text.strip():
            continue
        print(f"[austlii_parser] Parsing section {i+1}/{len(statute_texts)}...")
        edges = extract_edges_from_statute_text(text, model=model)
        # Tag with source hint if provided
        hint = item.get("source_hint", "")
        for edge in edges:
            if hint and not edge.get("source"):
                edge["source"] = hint
        all_edges.extend(edges)
        if delay_s > 0 and i < len(statute_texts) - 1:
            time.sleep(delay_s)
    return all_edges


# ── Hardcoded statute snippets for offline use ────────────────────────────────
# These are real statute text excerpts for testing the parser without network.

SAMPLE_STATUTE_TEXTS = [
    {
        "source_hint": "Residential Tenancies Act 1995 (SA) s.80",
        "text": """
        80—Form of notice
        (1) A notice of termination must be in writing.
        (2) A notice of termination that is not in writing is of no effect.
        """,
    },
    {
        "source_hint": "Residential Tenancies Act 1995 (SA) s.83(1)",
        "text": """
        83—Termination of periodic tenancy by landlord
        (1) A landlord may terminate a periodic residential tenancy agreement by giving the tenant
        not less than 90 days written notice. The notice must specify the day on which the
        residential tenancy agreement is terminated.
        """,
    },
    {
        "source_hint": "Residential Tenancies Act 1995 (SA) s.55A",
        "text": """
        55A—Frequency of rent increases
        (1) A landlord must not increase rent more than once in any period of 12 months.
        (2) A purported increase of rent in contravention of subsection (1) is of no effect.
        """,
    },
    {
        "source_hint": "Fair Work Act 2009 (Cth) s.382",
        "text": """
        382 When a person is protected from unfair dismissal
        A person is protected from unfair dismissal at a time if, at that time:
        (b) the person has completed a period of employment with his or her employer of at least
        the minimum employment period. The minimum employment period is:
        (i) if the employer is not a small business employer—6 months ending at that time; or
        (ii) if the employer is a small business employer—1 year ending at that time.
        """,
    },
    {
        "source_hint": "Fair Work Act 2009 (Cth) s.394(2)",
        "text": """
        394 Application for unfair dismissal remedy
        (2) The application must be made:
        (a) within 21 days after the dismissal took effect; or
        (b) within such further period as the FWC allows under subsection (3).
        """,
    },
]


if __name__ == "__main__":
    print("Testing AustLII parser with hardcoded statute snippets...\n")
    edges = parse_statute_batch(SAMPLE_STATUTE_TEXTS)
    print(f"\nExtracted {len(edges)} edges:")
    for e in edges:
        print(f"  {e['cause']} → {e['effect']} [{e.get('source', '')}] (conf={e['confidence']:.2f})")
