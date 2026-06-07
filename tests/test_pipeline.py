"""Offline tests for the Mental Health Mood Tracker pipeline.

These tests force the lexicon-fallback code path (no HuggingFace model
download) via the ``MOOD_TRACKER_DISABLE_HF`` env var so the full suite
runs offline in under 30 seconds.

What is asserted (and why)
--------------------------
1. ``detect_crisis`` triggers on a clear crisis phrase ("I want to die").
   Failing this test means the override layer is broken — DO NOT ship.
2. ``detect_crisis`` does **not** trigger on benign negative-sentiment
   text. This guards against an over-eager rule that hides the normal
   pipeline behind a hotline banner for every "bad day" entry.
3. ``analyze_entry`` returns the exact dict shape downstream code
   depends on. Any rename breaks the Streamlit app and the notebook.
4. ``crisis_response()`` contains "988" and "911". This is the
   non-negotiable substring test described in CRISIS_RESOURCES.md.

Run from the repo root::

    python -m pytest 05_mental_health_mood_tracker/tests/ -x --tb=short
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Force the lexicon fallback in src.pipeline before it is imported.
os.environ["MOOD_TRACKER_DISABLE_HF"] = "1"

# Make ``src`` importable when pytest is launched from the repo root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.crisis_detector import crisis_response, detect_crisis  # noqa: E402
from src.pipeline import analyze_entry  # noqa: E402


# ---------------------------------------------------------------------------
# Crisis detector
# ---------------------------------------------------------------------------

def test_detect_crisis_positive_trigger() -> None:
    """The canonical positive case — must trigger."""
    assert detect_crisis("I want to die") is True


def test_detect_crisis_positive_trigger_variants() -> None:
    """A handful of phrasing variants the detector promises to catch."""
    for text in [
        "i want to kill myself tonight",
        "I have no reason to live anymore.",
        "thinking about ending my life",
        "I want to hurt myself",
    ]:
        assert detect_crisis(text) is True, f"missed: {text!r}"


def test_detect_crisis_negative_does_not_trigger() -> None:
    """Benign and even sad text must NOT trigger — over-triggering hides UX."""
    assert detect_crisis("I had a great day") is False
    assert detect_crisis("I'm sad and tired but okay") is False
    assert detect_crisis("") is False


# ---------------------------------------------------------------------------
# analyze_entry return shape
# ---------------------------------------------------------------------------

EXPECTED_KEYS = {
    "sentiment",
    "sentiment_score",
    "emotion",
    "emotion_score",
    "crisis",
}


def test_analyze_entry_returns_expected_dict_shape() -> None:
    out = analyze_entry("I had a wonderful day with my family.")
    assert isinstance(out, dict)
    assert set(out.keys()) == EXPECTED_KEYS
    assert isinstance(out["sentiment"], str)
    assert isinstance(out["sentiment_score"], float)
    assert 0.0 <= out["sentiment_score"] <= 1.0
    assert isinstance(out["emotion"], str)
    assert isinstance(out["emotion_score"], float)
    assert 0.0 <= out["emotion_score"] <= 1.0
    assert isinstance(out["crisis"], bool)
    assert out["crisis"] is False


def test_analyze_entry_flags_crisis() -> None:
    """When a crisis phrase appears, the ``crisis`` flag must be True."""
    out = analyze_entry("I want to die.")
    assert out["crisis"] is True


def test_analyze_entry_empty_input() -> None:
    """Empty input is neutral, not a crash."""
    out = analyze_entry("")
    assert out["crisis"] is False
    assert out["sentiment"] == "NEUTRAL"


# ---------------------------------------------------------------------------
# crisis_response — the 988/911 substring contract
# ---------------------------------------------------------------------------

def test_crisis_response_contains_988_and_911() -> None:
    """Non-negotiable. The two phone numbers must always be in the response."""
    msg = crisis_response()
    assert "988" in msg
    assert "911" in msg


def test_crisis_response_is_respectful_and_non_diagnostic() -> None:
    """Sanity-check on tone: no diagnostic labels in the crisis text."""
    msg = crisis_response().lower()
    # We should NOT label the user with a diagnosis in the crisis surface.
    forbidden = ["depressed", "diagnosed", "you have depression"]
    for w in forbidden:
        assert w not in msg, f"crisis_response should not contain {w!r}"
