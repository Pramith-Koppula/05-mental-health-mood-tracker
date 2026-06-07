# Project 05 — Mental Health Mood Tracker

**SciEncephalon AI · Summer Intern Series 2026**

> **This is NOT a mental-health tool.** It is an educational ML exercise
> that scores the *language* in journal entries for sentiment and
> emotion. It is **not** a diagnostic instrument, **not** a screening
> tool, and **not** a therapist.
>
> ### If you are in crisis right now
>
> - **Call 911** for any immediate-danger emergency in the US.
> - **Call or text 988** for the US Suicide & Crisis Lifeline (free, 24/7).
> - **Text HOME to 741741** for the Crisis Text Line.
> - **LGBTQ+ youth:** The Trevor Project — 1-866-488-7386, or text START to 678-678.
> - **International:** <https://findahelpline.com>
>
> See [`CRISIS_RESOURCES.md`](./CRISIS_RESOURCES.md) for the full list.

---

## What this project is

A small NLP project where you:

1. Score short journal entries for **sentiment** (positive / negative /
   neutral) using a HuggingFace `sentiment-analysis` pipeline.
2. Score the same entries for **emotion** (joy, sadness, anger, fear, ...)
   using `j-hartmann/emotion-english-distilroberta-base`.
3. Visualize the results as an interactive **PyEcharts calendar
   heatmap** of daily mood across a month.
4. Layer a **rule-based crisis detector** on top of the model so that
   any entry containing phrases like *"I want to die"* skips the
   analysis and surfaces the 988 / 911 hotlines instead.

The whole pipeline runs offline on a laptop. When `transformers` is
unavailable, the pipeline silently falls back to a tiny lexicon scorer
that returns the same dict shape — so the notebook and the Streamlit
app keep working.

## Quick start

```bash
# from this folder
pip install -r requirements.txt

# 1. open the notebook and Run-All
jupyter notebook 05_mental_health_mood_tracker.ipynb

# 2. or launch the Streamlit demo
streamlit run app/streamlit_app.py

# 3. or run the tests (offline, no model download, < 30s)
python -m pytest tests/ -x --tb=short
```

## What's in this folder

```
05_mental_health_mood_tracker/
├── 05_mental_health_mood_tracker.ipynb  # the baseline notebook
├── README.md                            # you are here
├── MENTOR_NOTES.md                      # mentor-only
├── CRISIS_RESOURCES.md                  # 988 / 911 / Crisis Text Line / Trevor
├── model_card.md                        # what the model can/can't do
├── requirements.txt
├── src/
│   ├── pipeline.py                      # HF sentiment + emotion + crisis override
│   └── crisis_detector.py               # rule layer that wins over the model
├── app/
│   └── streamlit_app.py                 # 988/911 banner on every view
├── tests/
│   └── test_pipeline.py                 # ≥4 tests incl. crisis-detector positives
└── data/
    └── loader.py                        # synthetic 30-day journal corpus + BYO stub
```

## Week-by-week intern arc (5 coding weeks)

Mentor checkpoints are **Tuesday + Thursday at 2:30pm EST**. Tuesday is
unblocking; Thursday is the milestone demo.

### Week 1 — Jun 1 → Jun 5 — Baseline on synthetic journals
- Open the notebook and Run-All. Confirm every cell runs.
- Read `src/pipeline.py` and `src/crisis_detector.py` end-to-end. Be able
  to answer: "When does the crisis detector fire? What does it do then?"
- Demo at Thursday office hours: `streamlit run app/streamlit_app.py`
  on synthetic data, showing the calendar heatmap and the crisis banner.

### Week 2 — Jun 8 → Jun 12 — Bring your own journal corpus
- Use `data/loader.py::load_user_journals` to read a CSV of your own
  entries (or a public dataset — e.g. the [DailyDialog](https://yanran.li/dailydialog) emotion corpus).
- Re-run the notebook. Where do the heatmap colors change versus the
  synthetic data? Write 2-3 paragraphs in the notebook's wrap-up cell.
- **Privacy reminder.** Do not commit personal journal entries to git.
  Add the file to `.gitignore` and work locally.

### Week 3 — Jun 15 → Jun 19 — Stretch goal #1
Pick **one**:
- **Longitudinal mood patterns.** Add a rolling 7-day mood average and
  surface "you've had a quiet week" / "you've had a tough stretch"
  *gentle* messages (no diagnoses).
- **Topic modeling.** Add a small LDA or BERTopic pass over the journal
  corpus and show top topics per month.

### Week 4 — Jun 22 → Jun 26 — Stretch goal #2 + model card
- Ship a second stretch goal (multilingual support, integration with a
  mood-diary CSV, fairness audit on emotion-label distribution by
  gender pronouns, etc. — see `MENTOR_NOTES.md` for hints).
- Finalize `model_card.md`: what the model is, what it isn't, intended
  use, out-of-scope use, the crisis-detector rule layer, evaluation.

### Week 5 — Jun 29 → Jul 3 — Polish + demo
- Tighten the notebook narrative for a non-technical reader.
- Record a 5-minute demo video. Show the crisis banner. Show what
  happens when a crisis phrase is typed. Show the calendar heatmap.
- Commit, push, submit.

## Stretch goals (pick from these)

- **Longitudinal mood patterns.** Rolling means, simple change-point
  detection. Surface *gentle* nudges only.
- **Topic modeling.** LDA or BERTopic over the journal corpus.
- **Integration with mood diaries.** Read a CSV from a mood-tracking
  app and overlay on the heatmap.
- **Multilingual support.** Swap in `cardiffnlp/twitter-xlm-roberta-base-sentiment`
  or similar to score non-English entries.
- **Better crisis detector.** Train a small classifier on a public
  suicidal-ideation dataset (e.g. Reddit SuicideWatch) — but read the
  ethics note in MENTOR_NOTES.md first; this is **not** required and
  has real risks.

## Out of scope (do NOT build these)

- Clinical screening or diagnosis. Not what this is.
- Social-media integration ("score my tweets / DMs"). Privacy red flag.
- Sharing longitudinal data with anyone other than the user.
- Telling the user they have / don't have a condition. Ever.

## Ethics checklist

- [x] The app says "this is not a mental-health tool" near the top of
      every screen.
- [x] 988 and 911 are visible on every view, not buried at the bottom.
- [x] The crisis detector errs on the side of *over*-surfacing the
      hotline — over-triggering is the safe failure mode.
- [x] The pipeline does not phone home. All processing is local.
- [x] No telemetry. No logging of journal text outside the user's
      browser session (Streamlit `session_state` only).
- [x] The model card states the intended use, the out-of-scope uses,
      and the known limits (English-only, short text, no clinical
      validity).
- [x] Disclaimers appear on every user-facing string from the model.

## License

Educational use only. Not for clinical, diagnostic, or production use.
