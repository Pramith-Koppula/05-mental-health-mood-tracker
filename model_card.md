# Model Card — Mental Health Mood Tracker (Project 05)

> **988 / 911 reminder.** This system is not a clinical tool. If you
> are in crisis, **call 911** for immediate danger, or **call or text
> 988** for the US Suicide & Crisis Lifeline. See
> [`CRISIS_RESOURCES.md`](./CRISIS_RESOURCES.md) for the full list.

---

## Model details

**Name.** Mental Health Mood Tracker (Project 05, SciEncephalon AI
Summer Intern Series 2026).

**Owner.** SciEncephalon AI educational program; mentored by the
program lead. Intern-developed.

**Version.** Baseline (Week 1) — corresponds to
`05_mental_health_mood_tracker.ipynb` at first commit.

**Components.**
1. **Sentiment classifier.** HuggingFace pipeline using
   `distilbert-base-uncased-finetuned-sst-2-english`. Labels:
   `POSITIVE`, `NEGATIVE`. (Movie-review domain — see Limitations.)
2. **Emotion classifier.** HuggingFace pipeline using
   `j-hartmann/emotion-english-distilroberta-base`. Labels: `joy`,
   `sadness`, `anger`, `fear`, `surprise`, `disgust`, `neutral`.
3. **Lexicon fallback.** A tiny rule-based scorer that returns the
   same dict shape when `transformers` is unavailable. Used by the
   test suite so tests run offline.
4. **Rule-based crisis detector.** Substring match against
   `CRISIS_PHRASES` (`src/crisis_detector.py`). **Overrides** the
   classifiers — if it fires, the app surfaces 988 / 911 instead of
   model output.

## Intended use

- **Educational ML demo.** Show a high-school audience how a generic
  English sentiment / emotion classifier behaves on personal text.
- **Pedagogical example of safety layers.** Demonstrate why a
  rule-based override is necessary on top of an ML model in a
  safety-adjacent domain.
- **Interactive visualization practice.** Render a PyEcharts calendar
  heatmap of daily mood for the user's own journal entries.

## Out-of-scope use (do NOT use this for any of these)

- **Clinical screening or diagnosis** of depression, anxiety, suicidal
  ideation, or any other mental-health condition.
- **Risk prediction** ("how likely is this person to attempt
  suicide?"). The tool cannot do this and must not be used as if it
  could.
- **Replacement for a therapist, counselor, school nurse, or crisis
  hotline.** The tool exists alongside those resources, not in place
  of them.
- **Monitoring of other people.** Friends, family members,
  classmates, strangers on social media. The tool is designed for the
  user's own self-reflective journaling.
- **Production use, hosted public service**, or any non-educational
  deployment.

## Factors

| Factor | Notes |
|---|---|
| Language | English only. Multilingual is a documented stretch goal but not in the baseline. |
| Text length | Short (1–3 sentences). DistilBERT-SST2 is trained on short reviews and degrades on long entries. |
| Domain | Personal journal entries. Both classifiers are trained on out-of-domain corpora (movie reviews, online text). |
| Demographics | Unknown. The training data for both upstream models is not stratified by age, race, gender, or disability. |

## Metrics

The baseline notebook does **not** report a clinical-validity metric,
because the model has no clinical claim. The intern is expected to
report:

- **Agreement** with the sentiment / emotion label *expected* on the
  small synthetic corpus (sanity check, not validation).
- **Crisis-detector trigger rate** on the synthetic corpus (expected:
  ~0%, because the synthetic corpus contains no crisis phrases).
- **Crisis-detector positive-control test** on a hand-built set of
  the phrases in `CRISIS_PHRASES` (expected: 100% trigger).

## Evaluation data

`data/loader.py::load_synthetic_journals` returns a deterministic
30-entry journal corpus (seed 42). The corpus contains a mix of
moods deliberately chosen to be benign — no crisis phrases. This is
the *only* dataset shipped with the baseline.

## Training data

None. The two classifiers are used pre-trained from the HuggingFace
Hub. No fine-tuning is performed in the baseline.

## Quantitative analyses

To be filled in by the intern during Week 4 (model-card finalization).
Expected sections:

- Sensitivity / specificity of `detect_crisis` on a held-out positive
  set (the intern hand-builds ~20 paraphrases of crisis phrases).
- False-positive examples (entries that *sound* like crisis but are
  not — e.g., quoting song lyrics).
- Class distribution of `emotion` over the synthetic and BYO corpora.

## Ethical considerations

1. **988 / 911 surfaced on every user-facing view.** Hard requirement.
2. **Crisis detector errs on the side of over-triggering.** The cost
   of under-triggering is unacceptable in this domain.
3. **No telemetry, no cloud, no logging outside the user's browser.**
   Streamlit `session_state` is the entire memory of the app.
4. **The intern is asked to use non-diagnostic language** in every
   user-facing surface (notebook, README, slides, demo video).

## Caveats and recommendations

- Sentiment scores are not severity scores. A `NEGATIVE` score of
  `0.99` does not mean "severe depression". It means the language is
  more negative-coded than positive-coded.
- Emotion labels are coarse and not mutually exclusive in real text;
  the model returns only the top label.
- The crisis detector is a substring matcher. It will miss obfuscated
  phrasing ("I'm thinking about ending things" without the literal
  substring "end my life"). It is a floor, not a ceiling.
- **If you find yourself wanting to deploy this to other people:
  don't.** That is outside the scope of this educational project.
