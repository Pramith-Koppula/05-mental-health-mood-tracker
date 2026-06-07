# Crisis Resources

> **If you or someone you know is in immediate danger, call 911.**
> **If you are thinking about suicide or self-harm, call or text 988.**

This file is loaded by the Streamlit app and linked from the README. The list
below is intentionally short, US-first, and centered on hotlines that a
high-school student can actually reach. International users: see the bottom
of this file.

---

## United States

### 988 — Suicide & Crisis Lifeline
- **Call or text 988** from any phone in the US.
- 24 hours a day, 7 days a week, free, confidential.
- Web: <https://988lifeline.org>
- Chat: <https://988lifeline.org/chat/>
- Spanish: call 988 and press 2, or visit <https://988lineadevida.org>.

### 911 — Emergency Services
- **Call 911** for any medical, mental-health, or safety emergency that
  cannot wait.
- Use 911 when there is an active risk of harm to yourself or someone else.

### Crisis Text Line
- **Text HOME to 741741** in the US (and Canada).
- 24/7, free, confidential, English and Spanish.
- Web: <https://www.crisistextline.org>

### The Trevor Project — LGBTQ+ Youth (under 25)
- **Call 1-866-488-7386**
- **Text START to 678-678**
- 24/7, free, confidential, LGBTQ+ affirming.
- Web: <https://www.thetrevorproject.org>

### SAMHSA Helpline (substance use + mental health)
- **Call 1-800-662-HELP (4357)**
- 24/7, free, confidential, treatment-referral and information service.
- Web: <https://www.samhsa.gov/find-help/national-helpline>

---

## International

If you are outside the US, the directory below maintains a country-by-country
list of free crisis hotlines:

- **Find A Helpline** — <https://findahelpline.com>

For the United Kingdom: **Samaritans** — call 116 123 (free, 24/7).
For Canada: **Talk Suicide Canada** — call 1-833-456-4566.
For Australia: **Lifeline Australia** — call 13 11 14.

---

## How this file is used in the project

The Streamlit app (`app/streamlit_app.py`) shows the **988** and **911**
numbers in a banner that is visible on every screen, and links here for the
full list. The `src/crisis_detector.py` module produces a `crisis_response()`
string that always contains 988, 911, and the Crisis Text Line.

**This project is not a screening tool, not a diagnostic tool, and not a
substitute for talking to a human.** If you are worried about yourself or
someone else, call 988 or 911.
