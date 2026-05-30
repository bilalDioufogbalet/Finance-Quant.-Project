"""
utils/config.py — Mutable configuration shared across all utils modules.

The notebook sets these values once at startup before importing any utils:

    import utils.config as cfg
    cfg.FRED_API_KEY  = "your_key_here"
    cfg.DATE_TODAY_TS = pd.to_datetime("23/02/2026", dayfirst=True).normalize()

All utils functions call config.get_today() instead of reading DATE_TODAY_TS
from the notebook global scope.
"""

import pandas as pd

# Set by the notebook before any utils are used
FRED_API_KEY: str = ""
DATE_TODAY_TS = None  # pd.Timestamp or None


def get_today() -> pd.Timestamp:
    """Return DATE_TODAY_TS if set, otherwise today's date (normalized to midnight)."""
    if DATE_TODAY_TS is not None:
        return DATE_TODAY_TS
    return pd.Timestamp.today().normalize()
