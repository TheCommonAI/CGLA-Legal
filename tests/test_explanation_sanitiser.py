"""The explanation the user reads must never contain a hole.

When the model has no value for a slot it emits a placeholder. Deleting just the
placeholder leaves the sentence broken around the gap:

    "...until the notice period expires on [insert date]."
        -> "...until the notice period expires on ."

That shipped to production and is what these tests exist to prevent. On a tool
whose entire claim is not being confidently wrong, output that reads as a
malfunction costs more trust than a slightly blander sentence.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from query import _sanitize_explanation_parts  # noqa: E402

# A hole: a preposition or conjunction left dangling before punctuation or end,
# or doubled/orphaned punctuation where the value used to be.
_BROKEN = re.compile(
    r"\b(?:on|by|of|to|at|from|before|after|until|than|is|was)\s*[.,;!?]"
    r"|\s[.,;]"
    r"|\[\s*\]"
    r"|\(\s*\)",
    re.IGNORECASE,
)


def _sanitised(key, text):
    parts = {key: text}
    _sanitize_explanation_parts(parts)
    return parts[key]


def test_placeholder_sentence_is_removed_not_hollowed():
    out = _sanitised("means",
                     "You can stay until the notice period expires on [insert date]. "
                     "Contact Legal Aid SA on 1300 366 424.")
    assert "[insert" not in out
    assert "expires on ." not in out
    assert not _BROKEN.search(out), f"left a hole: {out!r}"
    assert "Legal Aid SA" in out, "the usable sentence should survive"


def test_mid_sentence_placeholder_does_not_leave_broken_grammar():
    out = _sanitised("why", "The notice was given on [insert date] which is less than 90 days.")
    assert not _BROKEN.search(out), f"left a hole: {out!r}"
    assert "given on which" not in out


def test_bare_placeholders_are_caught():
    for ph in ("[date]", "[deadline]", "[amount]", "[TBD]", "[your address]"):
        out = _sanitised("next_step", f"Lodge your application with SACAT by {ph}. Then wait.")
        assert ph not in out, f"{ph} survived"
        assert not _BROKEN.search(out), f"{ph} left a hole: {out!r}"


def test_case_citation_year_is_not_stripped():
    """Square brackets are load-bearing in case citations. Corrupting a real
    citation would be worse than the placeholder this sanitiser removes."""
    text = "In Smith v Jones [2021] SASC 1 the court held the notice invalid."
    assert _sanitised("why", text) == text


def test_hole_with_no_placeholder_is_caught():
    """The production case. The model wanted a date it was never given and wrote
    nothing at all — there is no bracket here to strip, so placeholder-matching
    alone missed it and the broken sentence shipped."""
    out = _sanitised("means",
                     "You can continue to live in your rental property until the notice "
                     "period expires on . If you need assistance, contact Legal Aid SA "
                     "on 1300 366 424.")
    assert "expires on ." not in out
    assert not _BROKEN.search(out), f"left a hole: {out!r}"
    assert "1300 366 424" in out, "the usable sentence should survive"


def test_clean_text_is_untouched():
    text = "Your notice period of 30 days is less than the 90 days required."
    assert _sanitised("why", text) == text


def test_legitimate_legal_phrasing_survives():
    """Guard against the hole-detector over-firing. These all contain a preposition
    followed later by punctuation and must not be touched."""
    for text in (
        "Apply to SACAT within 28 days of the notice. Bring your lease.",
        "The bond of $3000 exceeds the maximum of $2000, an overage of $1000.",
        "Contact Legal Aid SA on 1300 366 424.",
        "You were employed for 10 years, which is more than the 7-year threshold.",
    ):
        assert _sanitised("why", text) == text, f"wrongly trimmed: {text!r}"


def test_all_placeholder_text_empties_rather_than_breaking():
    """Caller backfills empties from the graph-derived fallback; a broken
    sentence would have no such recovery."""
    out = _sanitised("why", "The deadline is [insert date].")
    assert out == "" or not _BROKEN.search(out)
