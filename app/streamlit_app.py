"""
Streamlit demo for the Mental Health Mood Tracker.

Run from the repo root::

    streamlit run 05_mental_health_mood_tracker/app/streamlit_app.py

UI contract
-----------
- **Crisis banner is visible on EVERY view.** 988 and 911 appear at the
  top of the page before the user types anything. They remain visible
  in the sidebar too. The banner cannot be dismissed.
- The journal input → analyze → emotion/sentiment flow renders a
  PyEcharts calendar heatmap of prior entries.
- If ``detect_crisis()`` triggers on the user's text, the analysis
  panel is REPLACED with ``crisis_response()``. The sentiment/emotion
  numbers are NOT shown — that defeats the override.
- The sidebar links to the model card, the disclaimer, and
  CRISIS_RESOURCES.md.

This is intentionally a *thin* UI — all logic lives in ``src/pipeline.py``
and ``src/crisis_detector.py``.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

# Make ``src`` and ``data`` importable when the app is launched from anywhere.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from src.crisis_detector import crisis_response, detect_crisis  # noqa: E402
from src.pipeline import DISCLAIMER, analyze_entry  # noqa: E402

try:
    from data.loader import load_synthetic_journals  # noqa: E402
except Exception:
    load_synthetic_journals = None  # type: ignore


# ---------------------------------------------------------------------------
# Constants used across the page
# ---------------------------------------------------------------------------

CRISIS_BANNER_MD = (
    ":warning: **If you are in immediate danger, call 911.** "
    "**If you're thinking about suicide or self-harm, call or text 988** "
    "(US Suicide & Crisis Lifeline). "
    "Text HOME to 741741 for the Crisis Text Line."
)

SENTIMENT_COLORS = {
    "POSITIVE": "#10b981",   # green
    "NEUTRAL": "#6b7280",    # gray
    "NEGATIVE": "#ef4444",   # red
}


def show_crisis_banner() -> None:
    """Render the persistent crisis banner. Called on every view."""
    st.error(CRISIS_BANNER_MD)


def sentiment_badge(label: str, score: float) -> str:
    color = SENTIMENT_COLORS.get(str(label).upper(), "#6b7280")
    return (
        f"<span style='background:{color};color:white;padding:6px 14px;"
        f"border-radius:999px;font-weight:600;font-size:1.1rem;'>"
        f"{label} ({score:.2f})</span>"
    )


def emotion_badge(label: str, score: float) -> str:
    return (
        f"<span style='background:#0076A3;color:white;padding:6px 14px;"
        f"border-radius:999px;font-weight:600;font-size:1.1rem;'>"
        f"{label} ({score:.2f})</span>"
    )


# ---------------------------------------------------------------------------
# Session-state journal log
# ---------------------------------------------------------------------------

def _ensure_journal_log() -> None:
    """Initialize the in-memory journal log with synthetic priors if empty."""
    if "journal_log" in st.session_state:
        return

    entries: list[dict] = []
    if load_synthetic_journals is not None:
        try:
            df = load_synthetic_journals(n=30)
            for _, row in df.iterrows():
                # Score for the heatmap. detect_crisis flag is also stored
                # so a previously-flagged entry never renders its score.
                result = analyze_entry(row["entry"])
                # Map the sentiment label to a signed score in [-1, 1] so
                # the calendar heatmap reads "red = bad day, green = good day".
                sign = {
                    "POSITIVE": 1, "NEGATIVE": -1, "NEUTRAL": 0,
                    "positive": 1, "negative": -1, "neutral": 0,
                }.get(result["sentiment"], 0)
                score = sign * float(result["sentiment_score"])
                entries.append({
                    "date": row["date"],
                    "entry": row["entry"],
                    "score": round(score, 3),
                    "emotion": result["emotion"],
                    "crisis": result["crisis"],
                })
        except Exception:
            entries = []
    st.session_state["journal_log"] = entries


# ---------------------------------------------------------------------------
# PyEcharts calendar heatmap
# ---------------------------------------------------------------------------

def render_calendar_heatmap(entries: list[dict]) -> None:
    """Render a PyEcharts Calendar heatmap of daily mood scores.

    Per the project's "PyEcharts only" rule (CLAUDE.md), we use the
    PyEcharts ``Calendar`` chart — matching the notebook §6.
    """
    if not entries:
        st.caption("No entries yet. Add one above to see the calendar heatmap.")
        return

    try:
        from pyecharts import options as opts
        from pyecharts.charts import Calendar
    except Exception:
        st.caption(
            "PyEcharts isn't installed; calendar heatmap is skipped. "
            "Install with `pip install pyecharts`."
        )
        return

    # Only non-crisis entries contribute a mood score. Crisis entries are
    # left off the chart so the heatmap doesn't double as a "crisis log".
    data = [
        [e["date"].isoformat(), float(e["score"])]
        for e in entries
        if not e.get("crisis", False)
    ]
    if not data:
        st.caption("No non-crisis entries to plot.")
        return

    dates = [d for d, _ in data]
    year = dt.date.fromisoformat(dates[0]).year

    cal = (
        Calendar(init_opts=opts.InitOpts(width="900px", height="260px"))
        .add(
            "Mood",
            data,
            calendar_opts=opts.CalendarOpts(range_=year),
        )
        .set_global_opts(
            title_opts=opts.TitleOpts(title="Daily Mood (calendar heatmap)"),
            visualmap_opts=opts.VisualMapOpts(
                min_=-1, max_=1,
                orient="horizontal", is_piecewise=False, pos_bottom=0,
            ),
        )
    )

    # Render through streamlit by embedding the chart's HTML.
    html = cal.render_embed()
    st.components.v1.html(html, height=320, scrolling=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="Mental Health Mood Tracker",
        page_icon=":memo:",
        layout="centered",
    )

    # ---- crisis banner at the absolute top of the page ------------------
    show_crisis_banner()

    # ---- sidebar (also surfaces 988 / 911) ------------------------------
    with st.sidebar:
        st.markdown("### Mental Health Mood Tracker")
        st.markdown("**SciEncephalon AI · Intern Project 05**")
        st.markdown("---")
        st.error(
            "**Not a screening tool. Not a therapist.**\n\n"
            "Educational ML demo only. "
            "Call 911 (US) for emergencies. "
            "Call or text 988 for mental-health crises."
        )
        st.markdown("---")
        st.markdown("**Resources**")
        st.markdown(
            "- [Crisis resources (988, 911, Crisis Text Line, Trevor Project)]"
            "(../CRISIS_RESOURCES.md)\n"
            "- [Model card](../model_card.md)\n"
            "- [README](../README.md)\n"
            "- [988 Suicide & Crisis Lifeline](https://988lifeline.org)\n"
            "- [findahelpline.com (international)](https://findahelpline.com)"
        )

    # ---- main -----------------------------------------------------------
    st.title("Mental Health Mood Tracker")
    st.caption(
        "Write a short journal entry. The app scores the *language* "
        "for sentiment and emotion. **This is not a mental-health "
        "tool — it is an educational ML demo.**"
    )

    _ensure_journal_log()

    default_example = "Today felt long. Glad it's over. Calm tonight."
    text = st.text_area(
        "Your journal entry (free text):",
        value=default_example,
        height=140,
        help="A few sentences about your day. The app does not store this "
             "outside your browser session.",
    )

    if st.button("Analyze entry", type="primary"):
        if not text.strip():
            st.warning("Please write something first.")
            # Keep the banner visible even on the empty-input path.
            return

        # --- crisis override (wins over the model) -----------------------
        if detect_crisis(text):
            # Render the respectful crisis message INSTEAD of the analysis.
            st.markdown("#### A note before anything else")
            st.warning(crisis_response())
            # Re-show the banner near the response for double-visibility.
            show_crisis_banner()
            return

        # --- normal path -------------------------------------------------
        result = analyze_entry(text)

        st.markdown("#### Sentiment")
        st.markdown(
            sentiment_badge(result["sentiment"], result["sentiment_score"]),
            unsafe_allow_html=True,
        )

        st.markdown("#### Top emotion")
        st.markdown(
            emotion_badge(result["emotion"], result["emotion_score"]),
            unsafe_allow_html=True,
        )

        # Log this entry so the calendar heatmap updates.
        sign = {
            "POSITIVE": 1, "NEGATIVE": -1, "NEUTRAL": 0,
            "positive": 1, "negative": -1, "neutral": 0,
        }.get(result["sentiment"], 0)
        score = sign * float(result["sentiment_score"])
        st.session_state["journal_log"].append({
            "date": dt.date.today(),
            "entry": text,
            "score": round(score, 3),
            "emotion": result["emotion"],
            "crisis": result["crisis"],
        })

    st.markdown("#### Mood calendar")
    render_calendar_heatmap(st.session_state.get("journal_log", []))

    # ---- persistent disclaimer + banner at the bottom -------------------
    st.markdown("---")
    st.markdown(f":warning: **Disclaimer.** {DISCLAIMER}")
    show_crisis_banner()


if __name__ == "__main__":
    main()
