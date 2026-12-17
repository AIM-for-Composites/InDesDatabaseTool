"""Test setup: make the app and pipeline modules importable without the
heavy or network-bound dependencies (PyMuPDF, LangChain/Gemini clients).
Tests here never call an LLM or the network."""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINE = os.path.join(ROOT, "langchain-env", "Lib")
for p in (ROOT, PIPELINE):
    if p not in sys.path:
        sys.path.insert(0, p)


def _stub(name, **attrs):
    if name in sys.modules:
        return
    try:
        __import__(name)
        return
    except Exception:
        pass
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod


class _Dummy:
    def __init__(self, *a, **k):
        pass

    def invoke(self, *a, **k):
        raise RuntimeError("LLM calls are disabled in tests")


_stub("fitz")
_stub("langchain_google_genai", ChatGoogleGenerativeAI=_Dummy)
_stub("langchain_core")
_stub("langchain_core.messages", HumanMessage=_Dummy)
