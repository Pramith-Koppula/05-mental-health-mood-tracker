"""
Data loaders for the Mental Health Mood Tracker.

The notebook follows the project's "real-or-synthetic fallback" rule: try
the real corpus first; if it isn't available, synthesize a corpus with
the same schema so the downstream pipeline runs unchanged.

This module exposes two functions:

- ``load_synthetic_journals(n=30)``: returns a ``pandas.DataFrame`` with
  a 30-day journal corpus across moods. Safe to call offline.
- ``load_user_journals(path)``: stub for the BYO-corpus path used in
  Week 2 of the intern arc.

Both return a ``pandas.DataFrame`` with columns:
    date (datetime.date), entry (str).
"""

from __future__ import annotations

import datetime as dt
import random
from pathlib import Path

import numpy as np
import pandas as pd

# Same seeds as the notebook so the synthetic journal here matches the
# one in the .ipynb byte-for-byte.
_SEED = 42

# Same 30 entries as cell §3 of the notebook. Keep them identical so the
# pipeline trained / scored here matches the pipeline inside the .ipynb.
_BASE_ENTRIES: list[str] = [
    "Felt great today — went for a run and made breakfast with my mom.",
    "Stressful day. So much homework. Feeling overwhelmed.",
    "Had a fun lunch with friends. Laughed a lot.",
    "Couldn't focus. Headache all afternoon. A bit anxious.",
    "Wrote a song. Felt creative and proud of it.",
    "Argued with my sibling. Felt angry and a little sad.",
    "Quiet day. Read a book and felt calm.",
    "Tired from staying up late. Grumpy in the morning.",
    "Aced my chem test. Super relieved and happy.",
    "Felt lonely after school. Missed my friend who moved.",
    "Practice went well. Coach said I improved.",
    "Worried about college applications. Stomach in knots.",
    "Family dinner was warm. Felt loved.",
    "Bad day. Nothing went right. Frustrated.",
    "Went hiking. Sunshine. Felt grateful.",
    "Procrastinated all day. Feeling guilty.",
    "Helped a friend with their math. Felt useful.",
    "Couldn't sleep. Mind racing about everything.",
    "Did a good drawing. Calm and focused.",
    "Felt left out at lunch. Quiet sadness.",
    "Watched a comedy. Belly-laughed for the first time in a while.",
    "Argument with mom about screen time. Annoyed.",
    "Found a new song I love. Played it on repeat. Happy.",
    "Felt overwhelmed by homework, took a walk, felt a little better.",
    "Had a hard conversation with a friend. Sad but glad we talked.",
    "Played soccer in the rain. Wet and happy.",
    "Mid-term grades dropped. Disappointed in myself.",
    "Read in the library after school. Peaceful.",
    "Felt anxious about presentation tomorrow.",
    "Long week. Glad it's over. Calm tonight.",
]


def load_synthetic_journals(
    n: int = 30, start_date: dt.date | None = None, seed: int = _SEED
) -> pd.DataFrame:
    """Return a small, reproducible synthetic journal corpus.

    Parameters
    ----------
    n:
        Number of consecutive days of entries to return. If ``n`` is
        larger than the base corpus, entries are repeated (shuffled);
        if smaller, the first ``n`` entries are returned.
    start_date:
        First date in the returned frame. Defaults to ``today - n + 1``
        so the most recent entry is today.
    seed:
        Random seed for reproducibility. Default 42 matches the rest of
        the repo.

    Returns
    -------
    DataFrame with columns ``date`` (``datetime.date``) and
    ``entry`` (``str``), length ``n``.
    """
    np.random.seed(seed)
    random.seed(seed)

    entries = list(_BASE_ENTRIES)
    if n <= len(entries):
        entries = entries[:n]
    else:
        # Repeat & shuffle to reach n days without inventing new content.
        extra = []
        while len(entries) + len(extra) < n:
            shuf = list(_BASE_ENTRIES)
            random.shuffle(shuf)
            extra.extend(shuf)
        entries = entries + extra[: n - len(entries)]

    if start_date is None:
        start_date = dt.date.today() - dt.timedelta(days=n - 1)

    dates = [start_date + dt.timedelta(days=i) for i in range(n)]
    return pd.DataFrame({"date": dates, "entry": entries})


def load_user_journals(path: str | Path) -> pd.DataFrame:
    """Load a user-supplied journal corpus from CSV.

    Stretch goal (Week 2): swap the synthetic corpus for the intern's
    own journal entries (or a public dataset). The intern is
    responsible for writing the CSV in this schema:

        date,entry
        2026-06-01,"Felt okay today, did some homework."
        2026-06-02,"Walked the dog. Quiet evening."
        ...

    Parameters
    ----------
    path:
        Path to a CSV file with columns ``date`` and ``entry``.

    Returns
    -------
    DataFrame with the same shape as ``load_synthetic_journals``.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the CSV is missing the required columns.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"BYO journal corpus not found at {p}. "
            "Until you provide one, use load_synthetic_journals()."
        )
    df = pd.read_csv(p)
    required = {"date", "entry"}
    if not required.issubset(df.columns):
        missing = required - set(df.columns)
        raise ValueError(f"CSV is missing required columns: {missing}")
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["entry"] = df["entry"].astype(str)
    return df[["date", "entry"]].copy()
