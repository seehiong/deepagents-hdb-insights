"""
llm.py
------
The shared chat model for the whole package.

Configured entirely by environment (see `.env.example`):

    HDB_LLM_BASE_URL   OpenAI-compatible endpoint  (default: OpenRouter)
    HDB_LLM_MODEL      model name or alias
    HDB_LLM_API_KEY    key, when the endpoint needs one

For a local llama-server, point the base URL at it and use the `--alias` it
was started with as the model name; no key is needed.

Hosted free models are rate limited and can be withdrawn without notice. If
replies start failing, check https://openrouter.ai/models; `amazon/nova-2-lite-v1`
(paid, about $0.30/M input) is a reliable equivalent.
"""

import os

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from autonomous_hdb_deepagents.agent import config  # noqa: F401  (loads .env)

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning:free"

BASE_URL = os.getenv("HDB_LLM_BASE_URL") or DEFAULT_BASE_URL
MODEL = os.getenv("HDB_LLM_MODEL") or DEFAULT_MODEL

# Local servers ignore the key but the client still requires a non-empty value.
API_KEY = (
    os.getenv("HDB_LLM_API_KEY")
    or os.getenv("OPENROUTER_API_KEY")
    or "not-needed"
)

IS_LOCAL = "://localhost" in BASE_URL or "://127." in BASE_URL or "://192.168." in BASE_URL

llm = ChatOpenAI(
    api_key=SecretStr(API_KEY),
    base_url=BASE_URL,
    model=MODEL,
    temperature=0,
    # Local models generate on one GPU, so they get longer.
    timeout=300 if IS_LOCAL else 90,
    max_retries=2,
)

print(f"[LLM] {MODEL} via {BASE_URL}" + (" (local)" if IS_LOCAL else ""))
