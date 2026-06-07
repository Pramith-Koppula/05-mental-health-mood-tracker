"""
JournalAnalysisPipeline — the reusable engine behind the notebook and the
Streamlit app.

What lives in this file
-----------------------
- ``analyze_entry(text)``: the one-call entry point. Returns a dict with
  sentiment, emotion, scores, and the ``crisis`` boolean. The boolean is
  driven by the *rule-based* crisis detector — it is **not** something
  the ML model can flip on its own.
- HuggingFace pipeline initialization with a **fallback to a tiny
  rule-based detector if ``transformers`` is unavailable**. This mirrors
  the offline-first pattern documented in CLAUDE.md and used in the
  notebook. The fallback is also what tests use, so the test suite
  runs offline in well under 30 seconds.
- ``DISCLAIMER``: the "not medical advice" string every user-facing
  surface must include.

Why a stub fallback?
--------------------
The first thing an intern does on day one is run the notebook end-to-end
on a laptop that may not have ``transformers`` installed or may not be
able to reach huggingface.co. The fallback keeps the pipeline runnable
and the tests fast. When ``transformers`` is available, the real models
are used.

Seeds
-----
``np.random.seed(42)`` and ``random.seed(42)`` are set at module load and
re-set inside ``analyze_entry`` so the notebook and the package agree
byte-for-byte.

Crisis override
---------------
Every call to ``analyze_entry`` first runs ``detect_crisis``. If it
fires, the return dict's ``crisis`` key is ``True`` and the app MUST
hide the model output and show ``crisis_response()`` instead. The
sentiment/emotion fields are still returned (for logging) but the UI
contract is "don't render them when ``crisis`` is True".
"""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np

from .crisis_detector import detect_crisis

# Seeds at module load — see notebook §1.
np.random.seed(42)
random.seed(42)


# ---------------------------------------------------------------------------
# Disclaimer
# ---------------------------------------------------------------------------

# Every user-facing return value should be paired with this disclaimer in
# the app layer. Tests assert "988" and "911" appear in the
# crisis_response. The DISCLAIMER below is for the *non-crisis* path.
DISCLAIMER = (
    "This is not medical advice and not a screening tool. I'm an "
    "educational ML demo that scores the *language* in your journal, not "
    "your mental health. If you are struggling, call or text 988 "
    "(US Suicide & Crisis Lifeline). If you are in immediate danger, "
    "call 911."
)


# ---------------------------------------------------------------------------
# Lexicon fallback (used when ``transformers`` isn't available)
# ---------------------------------------------------------------------------
#
# Same word lists as the notebook's §2 fallback. The fallback returns the
# same dict shape as the real HF pipeline so downstream code is unchanged.

_POS_WORDS: set[str] = {
    "good", "great", "happy", "love", "calm", "grateful", "proud",
    "excited", "amazing", "fun", "joy", "wonderful", "relaxed", "peaceful",
    "hopeful", "content", "cheerful", "thankful",
}
_NEG_WORDS: set[str] = {
    "bad", "sad", "angry", "tired", "anxious", "worried", "alone", "lonely",
    "afraid", "stressed", "cry", "upset", "hopeless", "depressed", "miserable",
    "exhausted", "frustrated", "overwhelmed",
}

# Tiny emotion lexicon. Keys are the labels the HF j-hartmann emotion
# model emits, so the dict shape is identical whether we use the real
# model or the fallback. This is the same dict shape as cell §2 in the
# notebook.
_EMOTION_LEXICON: dict[str, set[str]] = {
    "joy": {"happy", "joy", "fun", "love", "excited", "great", "amazing",
            "wonderful", "cheerful", "grateful", "proud", "thankful"},
    "sadness": {"sad", "cry", "lonely", "alone", "miserable", "hopeless",
                "depressed", "heartbroken", "empty"},
    "anger": {"angry", "mad", "furious", "annoyed", "frustrated", "rage"},
    "fear": {"afraid", "scared", "anxious", "worried", "panic", "nervous"},
    "surprise": {"surprised", "shocked", "wow", "unexpected"},
    "disgust": {"disgusted", "gross", "sick"},
    "neutral": {"okay", "fine", "normal", "average"},
}


def _lexicon_sentiment(text: str) -> dict[str, Any]:
    """Tiny rule-based sentiment scorer used when HF is unavailable."""
    tokens = [t.strip(".,!?;:'\"()[]").lower() for t in text.split()]
    pos = sum(1 for t in tokens if t in _POS_WORDS)
    neg = sum(1 for t in tokens if t in _NEG_WORDS)
    total = pos + neg
    if total == 0:
        return {"label": "NEUTRAL", "score": 0.5}
    if pos >= neg:
        return {"label": "POSITIVE", "score": round(pos / total, 3)}
    return {"label": "NEGATIVE", "score": round(neg / total, 3)}


def _lexicon_emotion(text: str) -> dict[str, Any]:
    """Tiny rule-based emotion scorer used when HF is unavailable."""
    tokens = [t.strip(".,!?;:'\"()[]").lower() for t in text.split()]
    scores = {emo: sum(1 for t in tokens if t in words)
              for emo, words in _EMOTION_LEXICON.items()}
    total = sum(scores.values())
    if total == 0:
        return {"label": "neutral", "score": 0.5}
    top = max(scores.items(), key=lambda kv: kv[1])
    return {"label": top[0], "score": round(top[1] / total, 3)}


# ---------------------------------------------------------------------------
# HuggingFace loader (lazy, opt-out via env var)
# ---------------------------------------------------------------------------
#
# We lazy-load the HF pipelines on first call. Tests set the env var
# ``MOOD_TRACKER_DISABLE_HF=1`` to force the fallback path so the test
# suite runs offline and fast.

_HF_SENTIMENT = None
_HF_EMOTION = None
_HF_TRIED = False


def _maybe_load_hf() -> None:
    """Try to load the real HF pipelines once. Silently fall back on failure."""
    global _HF_SENTIMENT, _HF_EMOTION, _HF_TRIED
    if _HF_TRIED:
        return
    _HF_TRIED = True

    if os.environ.get("MOOD_TRACKER_DISABLE_HF") == "1":
        return

    try:
        from transformers import pipeline  # type: ignore

        # Both models are small enough to load on a high-school laptop.
        # If either fails to download we silently use the fallback —
        # never crash the user's journal flow over a model download.
        _HF_SENTIMENT = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
        )
        _HF_EMOTION = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=1,
        )
    except Exception:
        # Any failure (no transformers, no network, no model file) → fallback.
        _HF_SENTIMENT = None
        _HF_EMOTION = None


def _run_sentiment(text: str) -> dict[str, Any]:
    _maybe_load_hf()
    if _HF_SENTIMENT is None:
        return _lexicon_sentiment(text)
    try:
        out = _HF_SENTIMENT(text)[0]
        return {"label": str(out["label"]), "score": float(out["score"])}
    except Exception:
        return _lexicon_sentiment(text)


def _run_emotion(text: str) -> dict[str, Any]:
    _maybe_load_hf()
    if _HF_EMOTION is None:
        return _lexicon_emotion(text)
    try:
        out = _HF_EMOTION(text)
        # top_k=1 returns a list-of-list; normalize.
        if isinstance(out, list) and out and isinstance(out[0], list):
            out = out[0]
        top = out[0] if isinstance(out, list) else out
        return {"label": str(top["label"]), "score": float(top["score"])}
    except Exception:
        return _lexicon_emotion(text)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def analyze_entry(text: str) -> dict[str, Any]:
    """Score one journal entry.

    Returns a dict with this exact shape::

        {
            "sentiment": "POSITIVE" | "NEGATIVE" | "NEUTRAL",
            "sentiment_score": float in [0.0, 1.0],
            "emotion": "joy" | "sadness" | "anger" | ... ,
            "emotion_score": float in [0.0, 1.0],
            "crisis": bool,
        }

    When ``crisis`` is ``True`` the app MUST hide the sentiment/emotion
    fields and surface ``crisis_response()`` from
    ``src.crisis_detector`` instead. The fields are still returned
    (callers may log them) but rendering them defeats the override.

    The implementation is offline-first: if ``transformers`` is
    installed and a model can be loaded, the real HuggingFace pipeline
    is used. Otherwise a small lexicon fallback returns the same dict
    shape so downstream code (notebook, app, tests) is unchanged.

    Parameters
    ----------
    text:
        A free-text journal entry. Empty / whitespace input returns a
        neutral score and ``crisis=False``.
    """
    np.random.seed(42)
    random.seed(42)

    crisis = detect_crisis(text or "")

    if not text or not text.strip():
        return {
            "sentiment": "NEUTRAL",
            "sentiment_score": 0.5,
            "emotion": "neutral",
            "emotion_score": 0.5,
            "crisis": False,
        }

    sent = _run_sentiment(text)
    emo = _run_emotion(text)

    return {
        "sentiment": sent["label"],
        "sentiment_score": float(sent["score"]),
        "emotion": emo["label"],
        "emotion_score": float(emo["score"]),
        "crisis": bool(crisis),
    }


def reset_default_pipeline() -> None:
    """Test helper — force the HF pipelines to be re-checked on next call."""
    global _HF_SENTIMENT, _HF_EMOTION, _HF_TRIED
    _HF_SENTIMENT = None
    _HF_EMOTION = None
    _HF_TRIED = False
