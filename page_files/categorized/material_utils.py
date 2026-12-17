"""Small pure helpers shared by the Categorized Search and Upload pages.

Kept free of Streamlit and heavy imports so they can be unit tested.
"""
from __future__ import annotations

import os
import re
from typing import Optional, Tuple

# Longer names are listed first so "e-glass" wins over "glass" and
# "cyanate ester" wins over shorter keys.
MATRIX_MAP = {
    "cyanate ester": "Cyanate Ester",
    "cynate ester": "Cyanate Ester",  # common misspelling in the source data
    "polypropylene": "Polypropylene",
    "vinyl ester": "Vinyl Ester",
    "polyester": "Polyester",
    "phenolic": "Phenolic",
    "epoxy": "Epoxy",
    "nylon": "Nylon",
    "pa66": "PA66",
    "pa6": "PA6",
    "peek": "PEEK",
    "pei": "PEI",
    "pp": "Polypropylene",
}

FIBER_MAP = {
    "e-glass": "E-Glass Fiber",
    "s-glass": "S-Glass Fiber",
    "carbon": "Carbon Fiber",
    "aramid": "Aramid Fiber",
    "kevlar": "Kevlar Fiber",
    "basalt": "Basalt Fiber",
    "natural": "Natural Fiber",
    "glass": "Glass Fiber",
}

# Short abbreviations must stand alone ("PP", "PP/GF30"), otherwise "pp"
# matches PPS / PPSU and "pa6" matches PA66.
_SHORT_KEY_LEN = 4


def _find(text: str, mapping: dict) -> Optional[str]:
    for key in sorted(mapping, key=len, reverse=True):
        if len(key) <= _SHORT_KEY_LEN:
            if re.search(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", text):
                return mapping[key]
        elif key in text:
            return mapping[key]
    return None


def extract_matrix_fiber_from_abbr(abbr) -> Tuple[Optional[str], Optional[str]]:
    """Guess (matrix, fiber) from a composite's name or abbreviation."""
    if not isinstance(abbr, str):
        return None, None
    text = abbr.lower()
    return _find(text, MATRIX_MAP), _find(text, FIBER_MAP)


_UNSAFE_FILENAME_CHARS = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


def plot_image_filename(mat_abbr, property_name) -> str:
    """File name for a property's plot image: "{abbr}_{property}.png".

    Only characters that cannot appear in a file name (or that would create
    sub-folders, like "/") are replaced, so existing images such as
    "iPP_Melting temperature.png" keep their names.
    """
    name = f"{mat_abbr}_{property_name}"
    name = _UNSAFE_FILENAME_CHARS.sub("_", name).strip().rstrip(".")
    return f"{name}.png"


def get_gemini_api_key(secrets=None) -> str:
    """Read the Gemini key from the environment, then Streamlit secrets.

    Never hard-code the key in source: earlier commits of this repo did,
    and those keys are still visible in its public git history.
    """
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(var, "").strip()
        if val:
            return val
    if secrets is not None:
        try:
            return str(secrets.get("GEMINI_API_KEY", "") or "").strip()
        except Exception:
            return ""
    return ""
