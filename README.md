# InDeS Tool
Database for materials: a Streamlit app to browse polymer, fiber and composite
property data (Categorized Search) and to extract new data and plots from PDFs
with Gemini (Upload Data).

## Run the app

```bash
export GEMINI_API_KEY=...        # or put it in .streamlit/secrets.toml
streamlit run app.py
```

The key is read from `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), then from
Streamlit secrets. Never put a key in source code. `GEMINI_MODEL` pins the
model (default `gemini-2.5-flash`).

## Layout

- `app.py`, `page_files/`: the Streamlit app. `page_files/categorized/page1.py`
  is the search page, `page6.py` the PDF upload and extraction page, and
  `material_utils.py` holds the shared, tested helpers.
- `data/*.csv`: the polymer, fiber and composite tables the app loads.
- `images/`: plot images, named `{material_abbreviation}_{property_name}.png`.
- `langchain-env/Lib/`: the crawler and extraction pipeline (discovery,
  relevance filter, downloader, `Extraction.py`, `crawler_graph.py`).

## Tests

```bash
pip install pytest pandas pdfplumber requests
python -m pytest tests
```

The tests make no network or LLM calls.

## Repository cleanup (needs a maintainer)

- Earlier commits contain Gemini and OpenAI API keys. They were removed from
  the current files but are still in the public git history, so they must be
  revoked in Google AI Studio and the OpenAI dashboard.
- `langchain-env/` is a full Windows virtual environment (about 1.5 GB,
  59,000 files) with downloaded PDFs and a Chroma store. The pipeline code
  in `langchain-env/Lib/*.py` should move to its own folder (for example
  `pipeline/`) and the environment should be replaced by a
  `requirements.txt`.
