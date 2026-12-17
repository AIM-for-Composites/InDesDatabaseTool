import pytest

import Downloader
import Extraction
import Relevance


# ── value matching used by the evaluation metrics ──────────────────────────
@pytest.mark.parametrize(
    "pred, gt, expected",
    [
        ("150 MPa", "150 MPa", True),
        ("152", "150", True),          # within 5 %
        ("40", "-40", False),          # sign matters (Tg below zero)
        ("-40 C", "-40", True),
        ("1.2e9 Pa", "1.2e3", False),  # exponent is read, not dropped
        ("N/A.", "150", False),        # used to raise ValueError on "."
        ("1.2.3", "1.2", True),
        ("0", "0", True),
        ("0.5", "0", False),
        ("1.7", "1.5-2.0", True),      # inside a reported range
        ("1.7", "2.0 to 1.5", True),   # reversed range
        ("3", "1.5-2.0", False),
    ],
)
def test_value_match(pred, gt, expected):
    assert Extraction._value_match(pred, gt) is expected


# ── dedup must not merge different measurements ─────────────────────────────
def _row(value, cond="", **extra):
    r = {"material_name": "CF/PEEK", "property_name": "Tensile modulus",
         "section": "Mechanical", "value": value, "test_condition": cond,
         "unit": "GPa", "comments": ""}
    r.update(extra)
    return r


def test_dedup_keeps_different_conditions():
    rows = [_row("140", "23 C"), _row("120", "120 C")]
    assert len(Extraction._fuzzy_dedup(rows)) == 2


def test_dedup_keeps_different_values_same_condition():
    rows = [_row("140"), _row("135")]
    assert len(Extraction._fuzzy_dedup(rows)) == 2


def test_dedup_merges_true_duplicates_and_keeps_richer():
    rows = [_row("140"), _row("140", comments="ASTM D3039")]
    out = Extraction._fuzzy_dedup(rows)
    assert len(out) == 1 and out[0]["comments"] == "ASTM D3039"


def test_dedup_fills_blank_value():
    rows = [_row("N/A"), _row("140", comments="x")]
    out = Extraction._fuzzy_dedup(rows)
    assert len(out) == 1 and out[0]["value"] == "140"


# ── keys never reach logs ───────────────────────────────────────────────────
def test_redact_removes_keys():
    fake = "AIza" + "x" * 35
    msg = f"HTTPSConnectionPool url=/v1beta/models?key={fake}&alt=json failed; also {fake}"
    out = Extraction.redact(msg)
    assert fake not in out and "<redacted>" in out


def test_gemini_url_has_no_key(monkeypatch):
    monkeypatch.setattr(Extraction, "_PINNED_MODEL", "gemini-test")
    url = Extraction.gemini_url()
    assert "key=" not in url and url.endswith("models/gemini-test:generateContent")


# ── downloader URL filter ───────────────────────────────────────────────────
@pytest.mark.parametrize(
    "url, ok",
    [
        ("https://x.org/papers/deformation-of-cfrp.pdf", True),
        ("https://x.org/2024/performance_of_thermoplastic_composites.pdf", True),
        ("https://x.org/thermoforming/paper.pdf", True),
        ("https://x.org/applications-of-composites.pdf", True),
        ("https://x.org/forms/w9-form.pdf", False),
        ("https://x.org/course/syllabus.pdf", False),
        ("https://x.org/talk/slides.pdf", False),
        ("https://x.org/abs/1234", False),
    ],
)
def test_is_likely_paper_pdf(url, ok):
    assert Downloader.is_likely_paper_pdf(url) is ok


def test_looks_like_pdf():
    assert Downloader.looks_like_pdf(b"%PDF-1.7\n...")
    assert Downloader.looks_like_pdf(b"\xef\xbb\xbf\n%PDF-1.4")
    assert not Downloader.looks_like_pdf(b"<!DOCTYPE html><html>")


# ── relevance gate ──────────────────────────────────────────────────────────
def test_relevance_keeps_thermal_history_papers(monkeypatch):
    called = []
    monkeypatch.setattr(Relevance, "_claude_check",
                        lambda p: called.append(p) or {**p, "is_relevant": 1})
    papers = [{"title": "Effect of thermal history on carbon fiber PEEK composite laminate",
               "abstract": "tensile strength"}]
    out = Relevance.filter_papers(papers)
    assert out[0]["is_relevant"] == 1 and out[0]["_stage"] == "fast_include"
    assert not called


def test_relevance_still_excludes_off_topic(monkeypatch):
    monkeypatch.setattr(Relevance, "_claude_check", lambda p: pytest.fail("no LLM call"))
    out = Relevance.filter_papers([{"title": "Blockchain for finance", "abstract": ""}])
    assert out[0]["is_relevant"] == 0


@pytest.mark.parametrize(
    "reply",
    [
        '{"relevant": true, "confidence": 0.9, "reason": "r"}',
        '```json\n{"relevant": true, "confidence": 0.9, "reason": "r"}\n```',
        'Sure! {"relevant": true, "confidence": 0.9, "reason": "r"}',
        [{"type": "text", "text": '{"relevant": true, "confidence": 0.9, "reason": "r"}'}],
    ],
)
def test_parse_json_reply(reply):
    assert Relevance.parse_json_reply(reply)["relevant"] is True
