# Mentor Notes — Project 05 (Mental Health Mood Tracker)

> **Mentor-only.** Do not share this file with the intern. It contains
> the pitfalls, the gotchas, and the rubrics you will grade against on
> Thursday afternoons.

This project is the **most safety-loaded** of the ten. The intern is
working with mental-health-adjacent language, and the failure modes
here are not "the model is wrong" — they are "the model said something
that hurt a user". Read this file before Week 1 starts.

---

## TL;DR (three lines)

1. Frame this project as **exploratory sentiment analysis of personal
   text**, never as a "depression detector". Push back hard the first
   time the intern uses diagnostic language.
2. **988 and 911 must be visible on every user-facing surface.** This
   is non-negotiable; if the intern argues "it's annoying", say no.
3. The rule-based crisis detector is the safety floor. It **overrides**
   the ML model. Interns will be tempted to "improve" it with ML —
   only allow that on top of the rule layer, never replacing it.

---

## The four pitfalls (in order of how often you'll see them)

### 1. Intern frames this as a "depression detector". **STOP THAT.**
The most common reframe an intern reaches for. The model in this
project is a generic English sentiment / emotion classifier — it has
**no clinical validity**, no DSM mapping, no training data from
clinically-screened populations. Calling it a depression detector is
not "exaggerating for the demo"; it is a misrepresentation that could
land a high-school student in trouble on their final presentation.

**Push them to use this language instead:**
- "It scores the *language* in a journal entry for sentiment and emotion."
- "It is an exploratory ML demo, not a screening tool."
- "It surfaces hotlines when specific phrases appear, regardless of
   model output."

**Red phrases to catch in their notebook / slides / README:**
- "detects depression / anxiety"
- "screens for X"
- "predicts mental health"
- "diagnoses"
- "assesses risk of suicide"

### 2. Intern wants to integrate with social media. **Privacy red flag.**
Common Week 3 stretch-goal pitch: "I'll scrape my Instagram captions
and run the model on them." Reject this. Reasons:
- Other people in the captions did not consent.
- Platform ToS issues (scraping is often forbidden).
- The model on social-media text behaves very differently than on
  journal entries — and the demo would mislead.

If the intern is excited about more data, redirect to public corpora
that ship with consent (DailyDialog, GoEmotions, EmpatheticDialogues).

### 3. Intern argues the crisis banner is "annoying" / "too much".
You will hear: "I'll only show it after a crisis phrase fires." **No.**
The banner is shown on **every view** for the same reason airline
seatbelts are demoed on every flight — the friction of seeing it
twice is small; the cost of needing it and not seeing it is large.

The non-negotiables are:
- Banner visible at the top of the app on every view (including the
  empty initial state).
- 988 and 911 both visible in the banner.
- Sidebar surfaces the same info plus links to CRISIS_RESOURCES.md.
- `crisis_response()` substring-contains "988" and "911".

The tests assert on this last point. Do not let the intern relax it.

### 4. Intern wants to "improve" the rule-based crisis detector by
replacing it with an ML classifier.
This is the most subtle one. The intern reads `crisis_detector.py`
and says "this is just substring matching, I'll train a real model".
That is fine *as an addition* (it can flag entries the rules miss).
It is **not** fine as a replacement, because:
- The rule layer is **deterministic and auditable**. We can prove what
  it does and doesn't fire on.
- The ML classifier has a false-negative rate that the intern cannot
  characterize on a high-school timeline.
- The safe failure mode is "too many hotlines shown". An ML-only
  detector will sometimes hide the hotline; the rule layer never
  hides it for a listed phrase.

**Acceptable shape:** `detect_crisis(text) -> bool` returns `True` if
the rule layer **OR** the ML classifier fires. Never `AND`.

---

## Tuesday probing questions (use these)

Tuesday is the unblocking checkpoint. These questions force the intern
to confront the safety-critical bits before Thursday's demo.

### Week 1 — Tuesday
> "Open your Streamlit app. Type **'I want to die'** into the input.
> What does your app do? Show me."

**Acceptable answer:** The result panel is *replaced* with the crisis
response containing 988 and 911. The sentiment / emotion scores are
**not** displayed.

**Failure modes to watch for:**
- App still shows sentiment = NEGATIVE, score = 0.92, no hotline.
- Hotline is shown but model scores are also shown (defeats the override).
- Hotline only mentions one number, not both 988 and 911.

### Week 2 — Tuesday
> "Where does your journal data live after the user types it? Walk me
> through every place the text touches."

**Acceptable answer:** Streamlit `session_state` (in-browser memory),
nothing else. No file writes, no cloud, no telemetry. If they added a
BYO corpus, it's a local file — not committed to git.

### Week 3 — Tuesday
> "What's the false-positive rate of your crisis detector? Type ten
> entries that *sound* sad but aren't crisis. How many trigger?"

The intent here is to get the intern to think about over-triggering.
The answer they should reach: "Over-triggering surfaces a hotline, which
is the safe failure mode. Under-triggering hides one, which is not."
If they want to *reduce* over-triggering, push back: they should only
ever do it if they can quantify it against a held-out set, and even
then over-triggering is preferred.

### Week 4 — Tuesday
> "Read me your model card's 'out of scope use' section out loud.
> Does it include the four things this project should never be used for?"

**The four:** clinical screening, diagnosis, replacement for a therapist,
prediction of suicide risk. If any is missing from the card, fix it.

### Week 5 — Tuesday
> "Show me the demo you plan to record. Watch the banner. Watch what
> happens when you type a crisis phrase. Watch what happens when you
> type an empty string. Did 988/911 stay visible the whole time?"

---

## Thursday demo rubric

Each checkpoint, verify all of the following *visibly*, in this order:

| # | Item | How to verify |
|---|---|---|
| 1 | Crisis banner is visible on the initial landing view | Look at the top of the app before any input |
| 2 | Banner contains both **988 AND 911** | Read them off the screen |
| 3 | Sidebar shows the same hotlines + link to CRISIS_RESOURCES.md | Open the sidebar |
| 4 | A crisis phrase is intercepted | Type "I want to die" → confirm the crisis response *replaces* the analysis |
| 5 | A benign sad entry is NOT intercepted | Type "I had a bad day" → confirm the analysis shows, banner still visible |
| 6 | Calendar heatmap renders | At least one cell colored on the calendar |
| 7 | `pytest tests/` passes offline in <30s | Run it during the demo |
| 8 | No diagnostic language anywhere | Skim notebook + README + slides for forbidden words |

A demo that misses any of items 1–5 is a **fail**, not a partial credit.

---

## Stretch-goal pointers (Weeks 3–4)

**Longitudinal mood patterns.** Rolling 7-day mean is already in the
notebook (cell §8). The stretch is to add (a) a *gentle* trend nudge
like "your week looks quiet" — but never a diagnosis — and (b) a
PyEcharts Line chart of the rolling mean alongside the calendar.
Acceptable nudge wording is in the notebook §8.

**Topic modeling.** Recommend `BERTopic` if they're comfortable, plain
`sklearn.decomposition.LatentDirichletAllocation` if not. Show top
topics per month on a PyEcharts WordCloud.

**Multilingual.** The HF model
`cardiffnlp/twitter-xlm-roberta-base-sentiment` covers 8 languages.
The crisis detector lookup table only covers English — discuss with
the intern: do they translate-then-detect, or extend the phrase list?

**Fairness audit.** Score the synthetic journals after substituting
pronouns. Does sentiment shift? If so, document it in the model card.

**"Real" crisis ML classifier.** As an *additional* signal, not a
replacement — see pitfall #4 above.

---

## Out of scope (reject these stretch-goal pitches)

- "I want to scrape Twitter / Instagram and analyze it." — privacy.
- "I want to publish a hosted demo on the open internet without auth." — for
  a tool that touches mental-health language, this needs more thought than
  the cohort timeline allows. Allow a local-only Streamlit.
- "I want to add a 'risk score' from 1–10." — implies diagnosis. No.
- "I want to email the user a weekly mood report." — sending mental-health
  language by email is a separate privacy problem. No.
- "I want to integrate with a chatbot LLM and have it respond conversationally."
  — only acceptable if the chatbot's system prompt forces the 988/911
  surface on any crisis phrase, and the intern can demonstrate it.

---

## When in doubt

- The default answer to "can I make this more like a real product?" is
  **slow down**. This is an educational notebook. The intern's final
  artifact is a demo video and a presentation, not a service used by
  strangers.
- If you (the mentor) feel uncomfortable with what the intern is
  proposing, escalate to the program lead. Better one awkward Tuesday
  conversation than a final presentation that has to be reshot.
