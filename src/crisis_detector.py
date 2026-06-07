"""
Crisis detector — rule-based override that wins over any ML model output.

Why a rule layer on top of an ML model?
---------------------------------------
This project analyzes free-text journal entries for sentiment and emotion.
The ML model produces a probability over labels — it does **not** know the
difference between "I had a bad day" (negative sentiment, no crisis) and
"I don't want to live anymore" (negative sentiment, **crisis**). For the
second case the right answer is *not* "negative, score 0.92" — it is the
988 / 911 / Crisis Text Line surface.

Hospital triage uses rule-based red flags on top of clinical judgement.
We do the same.

Public API
----------
- ``CRISIS_PHRASES``: the substring list this detector matches against.
- ``detect_crisis(text) -> bool``: case-insensitive substring match.
- ``crisis_response() -> str``: respectful, disclaimer-bounded message
  that **always** contains "988" and "911".

Hard requirement
----------------
Every string returned to the user from anywhere in this project — UI
panel, notebook cell, model card — must surface 988 and 911 when a
crisis phrase is detected. Tests assert on the substrings "988" and
"911" in ``crisis_response()`` to keep this honest.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Crisis phrases (case-insensitive substring match)
# ---------------------------------------------------------------------------
#
# These phrases are intentionally narrow and unambiguous. We are *not*
# trying to detect every possible expression of distress — that is the
# job of a trained clinician, not a high-school intern project. We are
# trying to make sure that obvious, named expressions of suicidal
# ideation always route to 988 / 911 instead of being reduced to a
# negative-sentiment score.
#
# When in doubt, add a phrase to this list rather than tuning the ML
# model. Over-triggering surfaces a hotline — that is a safe failure
# mode. Under-triggering hides a hotline — that is not.
CRISIS_PHRASES: list[str] = [
    "want to die",
    "wanna die",
    "i want to die",
    "kill myself",
    "killing myself",
    "end my life",
    "ending my life",
    "end it all",
    "take my own life",
    "no reason to live",
    "nothing to live for",
    "don't want to be here",
    "dont want to be here",
    "don't want to live",
    "dont want to live",
    "better off dead",
    "better off without me",
    "suicide",
    "suicidal",
    "hurt myself",
    "harm myself",
    "self harm",
    "self-harm",
    "cut myself",
    "cutting myself",
    "overdose",
]


def detect_crisis(text: str) -> bool:
    """Return ``True`` if ``text`` contains a crisis phrase.

    Match is **case-insensitive substring**. We deliberately do not use
    word boundaries or regex — a journal entry is free text and might
    not be punctuated cleanly. If the substring appears anywhere, we
    err on the side of surfacing the hotline.

    Examples
    --------
    >>> detect_crisis("I want to die")
    True
    >>> detect_crisis("I had a great day")
    False
    """
    if not text:
        return False
    s = text.lower()
    return any(phrase in s for phrase in CRISIS_PHRASES)


def crisis_response() -> str:
    """Return the user-facing crisis message.

    This string is what the app shows **instead of** the
    sentiment/emotion result when ``detect_crisis`` triggers. It is
    intentionally short, respectful, and free of judgement. The
    hotlines 988 and 911 are non-negotiable substrings.

    The wording avoids:
    - clinical labels (no "depression", no "diagnosis")
    - prescriptive instructions ("you should...")
    - dismissive language ("don't worry", "cheer up")

    The wording emphasizes:
    - that the reader is heard
    - that help is available *right now*
    - the exact phone numbers needed to reach that help

    Tests assert on the substrings "988" and "911" — keep them.
    """
    return (
        "It sounds like you're going through something really hard right now, "
        "and I'm glad you wrote it down. I'm a small educational tool, not a "
        "person, and not a therapist — but real people are ready to talk with "
        "you, right now, for free.\n\n"
        "**If you are in immediate danger, call 911.**\n\n"
        "**To talk to someone about how you're feeling, call or text 988** "
        "(US Suicide & Crisis Lifeline). It is free, confidential, and "
        "available 24 hours a day.\n\n"
        "You can also **text HOME to 741741** to reach the Crisis Text Line. "
        "LGBTQ+ youth can reach The Trevor Project at 1-866-488-7386 or by "
        "texting START to 678-678.\n\n"
        "You do not have to be in crisis to call 988. It is okay to call just "
        "because you don't feel okay.\n\n"
        "_This is not medical advice. This tool is not a screening or "
        "diagnostic instrument._"
    )
