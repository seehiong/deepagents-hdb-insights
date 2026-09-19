"""Load .env for the standalone db/ scripts.

These run as `python db/<script>.py`, so they cannot import the package's
config module. Same contract as agent/config.py: real environment variables
win, and a .env present without python-dotenv installed raises rather than
being silently ignored -- see that module's docstring for why.
"""

import os

ENV_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")


def load_env() -> bool:
    if not os.path.isfile(ENV_FILE):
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
    load_dotenv(ENV_FILE, override=False)
    return True


load_env()
