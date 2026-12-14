# config.py
#
# Single source of truth for paths, ports, and model names. Every module reads
# its settings from here instead of hardcoding them, so the whole server can be
# reconfigured (or relocated) by editing this file or setting environment
# variables. Nothing here is personal: these are sensible defaults plus
# optional env overrides.

import os
from pathlib import Path

# Project root = the directory containing the `mcp_agent` package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_path(name: str, default: Path) -> Path:
    """Read a path from the environment, falling back to a default."""
    raw = os.environ.get(name)
    return Path(raw).expanduser() if raw else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# Server identity
# ---------------------------------------------------------------------------

# Name advertised to MCP clients and used in log lines.
SERVER_NAME = os.environ.get("MCP_AGENT_NAME", "mcp-agent")

# ---------------------------------------------------------------------------
# MCP server (HTTP transport)
# ---------------------------------------------------------------------------

MCP_HOST = os.environ.get("MCP_AGENT_HOST", "127.0.0.1")
MCP_PORT = _env_int("MCP_AGENT_PORT", 8000)

# ---------------------------------------------------------------------------
# Memory-browser web UI
# ---------------------------------------------------------------------------

WEBUI_HOST = os.environ.get("MCP_AGENT_WEBUI_HOST", "127.0.0.1")
WEBUI_PORT = _env_int("MCP_AGENT_WEBUI_PORT", 8081)

# ---------------------------------------------------------------------------
# Embedding endpoint (OpenAI-compatible /v1/embeddings)
# ---------------------------------------------------------------------------
# The memory system embeds each memory key against this endpoint. Point it at
# any server that implements the OpenAI embeddings API. A common local option
# is llama.cpp's `llama-server` running an embedding model, e.g.:
#
#   llama-server --embeddings --port 9000 -m <embedding-model>.gguf
#
EMBED_URL = os.environ.get("MCP_AGENT_EMBED_URL", "http://127.0.0.1:9000/v1/embeddings")
EMBED_MODEL = os.environ.get("MCP_AGENT_EMBED_MODEL", "text-embedding")
EMBED_TIMEOUT = _env_int("MCP_AGENT_EMBED_TIMEOUT", 10)

# ---------------------------------------------------------------------------
# Storage locations (runtime state lives under DATA_DIR; created on demand)
# ---------------------------------------------------------------------------

DATA_DIR = _env_path("MCP_AGENT_DATA_DIR", PROJECT_ROOT / "data")

MEMORIES_DIR = DATA_DIR / "memories"
DB_PATH = MEMORIES_DIR / "db.json"            # the memory database
MEAN_VEC_PATH = MEMORIES_DIR / "mean_vec.json"  # cached calibration vector
SNAPSHOT_DIR = MEMORIES_DIR / "snapshots"     # memUI automatic backups

GEMINI_USAGE_FILE = DATA_DIR / "gemini_usage.json"  # spend ledger
GEMINI_KEY_FILE = DATA_DIR / "gemini_api_key"       # fallback API key (chmod 600)

# ---------------------------------------------------------------------------
# Shipped assets (tracked in the repo)
# ---------------------------------------------------------------------------

# Generic sentences used to calibrate the embedding similarity metric (see
# mem_tools._mean_vec). Optional: the code falls back to estimating the
# reference vector from stored embeddings if this is missing.
MEAN_CORPUS_PATH = _env_path("MCP_AGENT_MEAN_CORPUS", PROJECT_ROOT / "corpus" / "mean_corpus.txt")

# The agent persona / policy, served as the `system://policy` resource.
PERSONA_PATH = _env_path("MCP_AGENT_PERSONA", PROJECT_ROOT / "persona.md")

# memUI frontend.
WEBUI_INDEX = PROJECT_ROOT / "webui" / "index.html"

# ---------------------------------------------------------------------------
# Similarity threshold
# ---------------------------------------------------------------------------
# Mean-centered cosine similarity below this is dropped from search results.
# Calibrated against the shipped corpus: real matches score >= ~0.5, unrelated
# text peaks around ~0.3. Adjust to taste.
ABS_MIN_SIM = float(os.environ.get("MCP_AGENT_MIN_SIM", "0.5"))