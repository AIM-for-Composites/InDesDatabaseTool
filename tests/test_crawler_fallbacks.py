"""Offline tests for download_pdf's fallback URL chain.

Proves: a blocked/rejected primary URL falls through to alternate OA
locations, the Unpaywall-by-DOI lookup is the last resort (and only fires
when everything else failed), and per-URL bookkeeping (transient vs final)
is kept for every link in the chain. No network: per-URL scripted responses.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import pdf_crawler as C
from tests.test_crawler_state import _Head, _Get, _real_pdf_bytes


@pytest.fixture
def env(tmp_path: Path, monkeypatch):
    """Per-URL scripted HTTP: script[url] = {"head": _Head, "get": _Get|None}."""
    monkeypatch.setattr(C.THROTTLE, "wait", lambda url: None)
    script: dict = {}
    unpaywall: dict = {"doi": None, "url": None, "calls": 0}

    def _for(url):
        return script.get(url, {"head": _Head(), "get": None})

    def fake_head(url, timeout=10, allow_redirects=True):
        return _for(url)["head"]

    def fake_get(url, **kw):
        return _for(url)["get"]

    def fake_unpaywall(doi):
        unpaywall["calls"] += 1
        unpaywall["doi"] = doi
        return unpaywall["url"]

    monkeypatch.setattr(C.SESSION, "head", fake_head)
    monkeypatch.setattr(C, "http_get", fake_get)
    monkeypatch.setattr(C, "unpaywall_pdf_url", fake_unpaywall)
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    state = C.CrawlerState(tmp_path / "state.json")
    return dict(script=script, unpaywall=unpaywall, pdf_dir=pdf_dir, state=state)


PUB = "http://publisher/paper.pdf"
REPO = "http://repository/paper.pdf"
REPO2 = "http://repository2/paper.pdf"
UPW = "http://unpaywall-host/paper.pdf"


def _cand(**kw):
    kw.setdefault("title", "Fallback paper")
    kw.setdefault("pdf_url", PUB)
    kw.setdefault("source", "openalex")
    return C.Candidate(**kw)


def test_blocked_primary_falls_through_to_alt(env):
    env["script"][PUB] = {"head": _Head(status=403), "get": None}
    env["script"][REPO] = {"head": _Head(), "get": _Get(_real_pdf_bytes())}
    row = C.download_pdf(_cand(alt_urls=[REPO]), env["pdf_dir"], env["state"])
    assert row is not None and row["url"] == REPO
    # primary stays transient (retryable), alt is final (saved)
    assert env["state"].failed[PUB] == 1
    assert PUB not in env["state"].seen_urls
    assert REPO in env["state"].seen_urls


def test_final_reject_of_primary_still_tries_alt(env):
    env["script"][PUB] = {"head": _Head(status=200, ctype="text/html"), "get": None}
    env["script"][REPO] = {"head": _Head(), "get": _Get(_real_pdf_bytes())}
    row = C.download_pdf(_cand(alt_urls=[REPO]), env["pdf_dir"], env["state"])
    assert row is not None and row["url"] == REPO
    assert PUB in env["state"].seen_urls          # html-typed URL is final


def test_unpaywall_is_last_resort_only(env):
    # everything in the chain fails -> the DOI lookup fires and succeeds
    env["script"][PUB] = {"head": _Head(status=403), "get": None}
    env["script"][REPO] = {"head": _Head(status=403), "get": None}
    env["script"][UPW] = {"head": _Head(), "get": _Get(_real_pdf_bytes())}
    env["unpaywall"]["url"] = UPW
    row = C.download_pdf(_cand(alt_urls=[REPO], doi="10.1/x"),
                         env["pdf_dir"], env["state"])
    assert row is not None and row["url"] == UPW
    assert env["unpaywall"]["calls"] == 1 and env["unpaywall"]["doi"] == "10.1/x"


def test_unpaywall_not_consulted_when_alt_succeeds(env):
    env["script"][PUB] = {"head": _Head(status=403), "get": None}
    env["script"][REPO] = {"head": _Head(), "get": _Get(_real_pdf_bytes())}
    row = C.download_pdf(_cand(alt_urls=[REPO], doi="10.1/x"),
                         env["pdf_dir"], env["state"])
    assert row is not None and row["url"] == REPO
    assert env["unpaywall"]["calls"] == 0


def test_no_doi_means_no_unpaywall_lookup(env):
    env["script"][PUB] = {"head": _Head(status=403), "get": None}
    assert C.download_pdf(_cand(), env["pdf_dir"], env["state"]) is None
    assert env["unpaywall"]["calls"] == 0


def test_chain_skips_already_final_urls(env):
    env["state"].mark_final(PUB)
    env["script"][REPO] = {"head": _Head(), "get": _Get(_real_pdf_bytes())}
    row = C.download_pdf(_cand(alt_urls=[REPO]), env["pdf_dir"], env["state"])
    assert row is not None and row["url"] == REPO


def test_duplicate_urls_in_chain_tried_once(env):
    env["script"][PUB] = {"head": _Head(status=403), "get": None}
    C.download_pdf(_cand(alt_urls=[PUB, PUB]), env["pdf_dir"], env["state"])
    assert env["state"].failed[PUB] == 1          # one attempt, not three


def test_unpaywall_url_matching_a_tried_url_is_not_retried(env):
    env["script"][PUB] = {"head": _Head(status=403), "get": None}
    env["unpaywall"]["url"] = PUB                 # lookup returns the same URL
    assert C.download_pdf(_cand(doi="10.1/x"), env["pdf_dir"], env["state"]) is None
    assert env["state"].failed[PUB] == 1


def test_openalex_alt_locations_harvested(env, monkeypatch):
    work = {
        "display_name": "Thermoplastic composite tensile modulus datasheet PEEK",
        "publication_year": 2026,
        "doi": "https://doi.org/10.1/x",
        "best_oa_location": {"pdf_url": PUB},
        "locations": [
            {"pdf_url": PUB},                       # same as primary — dropped
            {"pdf_url": REPO},
            {"pdf_url": None},                      # location without a PDF
            {"pdf_url": REPO2},
            {"pdf_url": "http://x/slide-deck.pdf"}, # junk-filtered
        ],
    }

    class _R:
        url = "http://api"
        def json(self):
            return {"results": [work]}

    monkeypatch.setattr(C, "http_get", lambda url, **kw: _R())
    cands = list(C.search_openalex("peek", 5))
    assert len(cands) == 1
    assert cands[0].pdf_url == PUB
    assert cands[0].alt_urls == [REPO, REPO2]
    assert cands[0].doi == "10.1/x"


def _openalex_response(monkeypatch, work):
    class _R:
        url = "http://api"
        def json(self):
            return {"results": [work]}
    monkeypatch.setattr(C, "http_get", lambda url, **kw: _R())


TITLE = "Thermoplastic composite tensile modulus datasheet PEEK"


def test_openalex_no_discovery_time_unpaywall_lookup(env, monkeypatch):
    """A work without any known PDF URL is still yielded (DOI-resolvable at
    download time) — discovery must NOT hit the Unpaywall API per work."""
    _openalex_response(monkeypatch, {
        "display_name": TITLE, "publication_year": 2026,
        "doi": "https://doi.org/10.1/x",
        "best_oa_location": {}, "locations": [],
    })
    cands = list(C.search_openalex("peek", 5))
    assert env["unpaywall"]["calls"] == 0
    assert len(cands) == 1 and cands[0].pdf_url == "" and cands[0].doi == "10.1/x"
    # ...and the download chain resolves it via Unpaywall, on demand
    # (restore the per-URL HTTP fake the _openalex_response patch replaced)
    monkeypatch.setattr(
        C, "http_get",
        lambda url, **kw: env["script"].get(url, {"get": None})["get"])
    env["script"][UPW] = {"head": _Head(), "get": _Get(_real_pdf_bytes())}
    env["unpaywall"]["url"] = UPW
    row = C.download_pdf(cands[0], env["pdf_dir"], env["state"])
    assert row is not None and row["url"] == UPW


def test_openalex_alt_promoted_when_primary_missing(env, monkeypatch):
    _openalex_response(monkeypatch, {
        "display_name": TITLE, "publication_year": 2026,
        "doi": "https://doi.org/10.1/x",
        "best_oa_location": {}, "locations": [{"pdf_url": REPO}],
    })
    cands = list(C.search_openalex("peek", 5))
    assert len(cands) == 1
    assert cands[0].pdf_url == REPO and cands[0].alt_urls == []


def test_openalex_urlless_doiless_work_dropped(env, monkeypatch):
    _openalex_response(monkeypatch, {
        "display_name": TITLE, "publication_year": 2026,
        "doi": None, "best_oa_location": {}, "locations": [],
    })
    assert list(C.search_openalex("peek", 5)) == []
