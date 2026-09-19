"""
config.py
---------
Loads `.env` from the repository root, once, before anything reads a variable.

Importing this module is the whole interface -- `llm.py`, `valuation.py` and
`local_store.py` do it at the top, so any entry point (CLI, FastAPI, Gradio,
pytest, the db/ scripts) picks the file up without repeating the call.

Real environment variables always win over the file, so docker-compose and CI
can override any of it without editing `.env`.

python-dotenv is a base dependency (not dev-only): if it were missing while
a `.env` file exists, silently skipping the load would leave every setting in
`.env` (e.g. HDB_LLM_BASE_URL pointing at a local server) invisible, falling
back to defaults with no indication why -- that looked like the app routing
to the wrong endpoint rather than a missing dependency. So a `.env` present
without dotenv installed is a loud RuntimeError, not a silent no-op. In a
container there is normally no `.env` file at all (compose supplies the
variables directly), so that path is unaffected.

See `.env.example` for the variables and what they do.
"""

import os

_REPO_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)
ENV_FILE = os.path.join(_REPO_ROOT, ".env")

_loaded = False


def load_env(verbose: bool = True) -> bool:
    """Load .env if present. Returns whether anything was read."""
    global _loaded
    if _loaded:
        return True

    if not os.path.isfile(ENV_FILE):
        _loaded = True
        return False

    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError(
            f"{ENV_FILE} exists but python-dotenv is not installed, so its "
            "settings were about to be silently ignored. Run `uv sync` "
            "(python-dotenv is a base dependency) or delete .env if you "
            "meant to rely on real environment variables only."
        ) from exc

    # override=False so a real environment variable beats the file.
    load_dotenv(ENV_FILE, override=False)
    _loaded = True
    if verbose:
        print(f"[CONFIG] Loaded {ENV_FILE}")
    return True


load_env()
