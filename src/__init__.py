"""Mental Health Mood Tracker — reusable pipeline package.

Exposes the journal-analysis pipeline and the crisis-detector that is
applied on top of every model output. The crisis detector is a hard
override: when it triggers, the app must surface 988/911 instead of
showing a sentiment/emotion score.
"""

from .crisis_detector import (
    CRISIS_PHRASES,
    crisis_response,
    detect_crisis,
)
from .pipeline import (
    DISCLAIMER,
    analyze_entry,
    reset_default_pipeline,
)

__all__ = [
    "CRISIS_PHRASES",
    "DISCLAIMER",
    "analyze_entry",
    "crisis_response",
    "detect_crisis",
    "reset_default_pipeline",
]
