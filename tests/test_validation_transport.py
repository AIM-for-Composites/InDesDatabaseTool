"""Fix plan 1.9-1.12 (complaints C5, C6 and the key-in-URL note): truncated
Gemini replies, failure records per sha1, model stamp, key in a header."""

from __future__ import annotations

from pathlib import Path

import fitz
import pytest
import requests

import batch_ingest as bi
import extraction as E


class _Resp:
    def __init__(self, data, status=200):
        self._data = data
        self.status_code = status
        self.headers = {}
        self.text = ""

    def json(self):
        return self._data


def _pdf_bytes(text="Tensile strength 2410 MPa. " * 20) -> bytes:
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), text, fontsize=8)
    data = doc.tobytes()
    doc.close()
    return data


def _reply(finish="STOP", text='{"materials": []}', out_tokens=12):
    return {"candidates": [{"finishReason": finish, "content": {"parts": [{"text": text}]}}],
            "usageMetadata": {"promptTokenCount": 900, "candidatesTokenCount": out_tokens}}


# --------------------------------------------------------------------------
# 1.12: the key goes in the x-goog-api-key header, never in the URL
# --------------------------------------------------------------------------

def test_key_moves_from_url_to_header(monkeypatch):
    seen = {}

    def fake_request(method, url, timeout=None, **kw):
        seen["url"], seen["headers"] = url, kw.get("headers") or {}
        return _Resp({})

    monkeypatch.setattr(E.requests, "request", fake_request)
    url = E.GEMINI_URL_TEMPLATE.format(model="m", key="SECRET123")
    E.gemini_request(url, {"x": 1})
    assert "SECRET123" not in seen["url"] and "key=" not in seen["url"]
    assert seen["headers"]["x-goog-api-key"] == "SECRET123"
    assert seen["url"].endswith("/models/m:generateContent")


def test_key_moves_for_file_status_url_and_keeps_other_params(monkeypatch):
    seen = {}

    def fake_request(method, url, timeout=None, **kw):
        seen["url"], seen["headers"] = url, kw.get("headers") or {}
        return _Resp({})

    monkeypatch.setattr(E.requests, "request", fake_request)
    E._request_with_retry("GET", "https://h/v1beta/files/abc?alt=json&key=K9", _sleep=lambda s: None)
    assert seen["url"] == "https://h/v1beta/files/abc?alt=json"
    assert seen["headers"]["x-goog-api-key"] == "K9"


def test_connection_error_text_carries_no_key(monkeypatch, tmp_path):
    def boom(method, url, timeout=None, **kw):
        raise requests.ConnectionError(f"Max retries exceeded with url: {url}?key=LEAK")

    monkeypatch.setattr(E.requests, "request", boom)
    monkeypatch.setattr(bi, "extract_from_pdf",
                        lambda b, n, k: E.gemini_request("https://h/m?key=LEAK", {}, _sleep=lambda s: None))
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(_pdf_bytes())
    res = bi.process_pdf(pdf, bi.init_db(tmp_path / "m.sqlite"), "LEAK")
    assert res.error.startswith("gemini_error:") and "LEAK" not in res.error


def test_redact_key():
    assert E.redact_key("GET https://h/x?alt=1&key=abc123 failed") == \
        "GET https://h/x?alt=1&key=REDACTED failed"


# --------------------------------------------------------------------------
# 1.9: finishReason and token counts; MAX_TOKENS -> doc_status 'truncated'
# --------------------------------------------------------------------------

def test_max_tokens_reply_is_truncated(monkeypatch):
    monkeypatch.setattr(E, "gemini_request",
                        lambda url, payload: _Resp(_reply("MAX_TOKENS", '{"materials": [{"mat', 65536)))
    ext = E.extract_from_pdf(_pdf_bytes(), "a.pdf", "k")
    assert ext.doc_status == "truncated"
    assert ext.finish_reason == "MAX_TOKENS" and ext.output_tokens == 65536


def test_good_reply_records_tokens(monkeypatch):
    raw = ('{"materials": [{"material_name": "PEEK", "material_class": "Polymer", "properties": '
           '[{"section": "Mechanical", "property_name": "Tensile strength", "value_raw": "2410", '
           '"unit": "MPa", "source_quote": "Tensile strength 2410 MPa", "page": 1}]}]}')
    monkeypatch.setattr(E, "gemini_request", lambda url, payload: _Resp(_reply("STOP", raw, 77)))
    ext = E.extract_from_pdf(_pdf_bytes(), "a.pdf", "k")
    assert ext.doc_status == "ok" and ext.finish_reason == "STOP" and ext.output_tokens == 77


def test_no_reply_is_request_failed(monkeypatch):
    monkeypatch.setattr(E, "gemini_request", lambda url, payload: None)
    assert E.extract_from_pdf(_pdf_bytes(), "a.pdf", "k").doc_status == "request_failed"


# --------------------------------------------------------------------------
# 1.11: the model stamp is the model in the request URL
# --------------------------------------------------------------------------

def test_model_stamp_follows_runtime_swap(monkeypatch):
    urls = []
    raw = ('{"materials": [{"material_name": "PEEK", "material_class": "Polymer", '
           '"properties": []}]}')

    def fake(url, payload):
        urls.append(url)
        return _Resp(_reply("STOP", raw))

    monkeypatch.setattr(E, "gemini_request", fake)
    monkeypatch.setattr(E, "GEMINI_MODEL", "gemini-swapped")
    ext = E.extract_from_pdf(_pdf_bytes(), "a.pdf", "k")
    assert "gemini-swapped" in urls[0]
    assert ext.model == "gemini-swapped"
    assert E.Extraction().model == "gemini-swapped"
    rows = E.to_rows(E.Extraction(materials=[E.Material(
        material_name="PEEK", properties=[E.Property(section="Mechanical", property_name="x",
                                                     value_raw="1")])]), "a.pdf", "s")
    assert rows[0].model == "gemini-swapped"


# --------------------------------------------------------------------------
# 1.10: an unusable extraction is recorded per sha1 and not re-sent forever
# --------------------------------------------------------------------------

def test_failed_extraction_recorded_and_skipped_after_limit(monkeypatch, tmp_path):
    calls = []

    def fake_extract(pdf_bytes, name, key):
        calls.append(name)
        return E.Extraction(doc_status="truncated", finish_reason="MAX_TOKENS", output_tokens=65536)

    monkeypatch.setattr(bi, "extract_from_pdf", fake_extract)
    pdf = tmp_path / "long.pdf"
    pdf.write_bytes(_pdf_bytes())
    conn = bi.init_db(tmp_path / "m.sqlite")

    for _ in range(bi.MAX_EXTRACTION_ATTEMPTS):
        assert bi.process_pdf(pdf, conn, "k").error == "truncated"
    row = conn.execute("SELECT reason, attempts, finish_reason, output_tokens "
                       "FROM extraction_failures").fetchone()
    assert row == ("truncated", bi.MAX_EXTRACTION_ATTEMPTS, "MAX_TOKENS", 65536)

    res = bi.process_pdf(pdf, conn, "k")
    assert res.error.startswith("skipped_failed:truncated")
    assert len(calls) == bi.MAX_EXTRACTION_ATTEMPTS          # not re-sent

    bi.process_pdf(pdf, conn, "k", retry_failed=True)           # --retry-failed
    assert len(calls) == bi.MAX_EXTRACTION_ATTEMPTS + 1


def test_transient_failure_is_not_recorded_and_success_clears(monkeypatch, tmp_path):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(_pdf_bytes())
    conn = bi.init_db(tmp_path / "m.sqlite")
    monkeypatch.setattr(bi, "extract_from_pdf",
                        lambda b, n, k: E.Extraction(doc_status="request_failed"))
    assert bi.process_pdf(pdf, conn, "k").error == "request_failed"
    assert conn.execute("SELECT count(*) FROM extraction_failures").fetchone()[0] == 0

    monkeypatch.setattr(bi, "extract_from_pdf",
                        lambda b, n, k: E.Extraction(doc_status="empty_extraction"))
    bi.process_pdf(pdf, conn, "k")
    assert conn.execute("SELECT count(*) FROM extraction_failures").fetchone()[0] == 1

    good = E.Extraction(materials=[E.Material(
        material_name="PEEK", material_class="Polymer",
        properties=[E.Property(section="Mechanical", property_name="Tensile strength",
                               value_raw="2410", unit="MPa", page=1, value_num=2410.0)])])
    monkeypatch.setattr(bi, "extract_from_pdf", lambda b, n, k: good)
    assert bi.process_pdf(pdf, conn, "k").error is None
    assert conn.execute("SELECT count(*) FROM extraction_failures").fetchone()[0] == 0
