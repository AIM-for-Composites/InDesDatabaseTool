import os

import pytest

from page_files.categorized.material_utils import (
    extract_matrix_fiber_from_abbr,
    get_gemini_api_key,
    plot_image_filename,
)


@pytest.mark.parametrize(
    "abbr, matrix, fiber",
    [
        ("Epoxy + 44% Carbon fiber", "Epoxy", "Carbon Fiber"),
        ("PEEK/E-glass", "PEEK", "E-Glass Fiber"),
        ("Vinyl ester S-glass laminate", "Vinyl Ester", "S-Glass Fiber"),
        ("Cynate Ester + 55% Carbon Fiber", "Cyanate Ester", "Carbon Fiber"),
        ("PP/GF30 glass", "Polypropylene", "Glass Fiber"),
        ("PPS carbon", None, "Carbon Fiber"),  # PPS is not polypropylene
        ("PA66 glass", "PA66", "Glass Fiber"),  # not PA6
        ("PA6 glass", "PA6", "Glass Fiber"),
        (None, None, None),
    ],
)
def test_matrix_fiber(abbr, matrix, fiber):
    assert extract_matrix_fiber_from_abbr(abbr) == (matrix, fiber)


def test_plot_filename_keeps_existing_names():
    # Names already in images/ must still resolve.
    assert plot_image_filename("iPP", "Melting temperature") == "iPP_Melting temperature.png"
    assert (
        plot_image_filename("ASAAAA", "Coefficient 'a' for average equivalent strain")
        == "ASAAAA_Coefficient 'a' for average equivalent strain.png"
    )


def test_plot_filename_strips_path_characters():
    name = plot_image_filename("CF/PEEK", "Stress/strain: 0-1%?")
    assert "/" not in name and "\\" not in name and ":" not in name and "?" not in name
    assert name.endswith(".png")


def test_api_key_from_env(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", " abc ")
    assert get_gemini_api_key() == "abc"


def test_api_key_from_secrets(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert get_gemini_api_key({"GEMINI_API_KEY": "s3"}) == "s3"
    assert get_gemini_api_key(None) == ""
