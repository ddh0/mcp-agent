# mem_tools.py
#
# Memory database tools.
#
# Memories are key/value records. Each key is embedded into a vector via a
# local OpenAI-compatible embeddings endpoint; recall is a semantic search
# over those vectors. Similarity is mean-centered (see _cossim) so that the
# shared "anisotropy" component of the embedding space does not inflate every
# score toward a constant.

import base64
import hashlib
import json
import os
import threading
import urllib.error
import urllib.request
from typing import Optional

import numpy as np

from . import config
from .core import serve, tool_failure, tool_success

DB_PATH = str(config.DB_PATH)
REQUEST_TIMEOUT = config.EMBED_TIMEOUT

# Mean-centered cosine below this is dropped from search results.
ABS_MIN_SIM = config.ABS_MIN_SIM

_LOCK = threading.RLock()  # reentrant lock guarding every read/modify/write


def _get_id() -> str:
    return base64.urlsafe_b64encode(os.urandom(9)).decode()


def _embed(text: str) -> np.ndarray:
    """Return an L2-normalized float32 embedding for `text` via the local
    OpenAI-compatible endpoint. Raises RuntimeError on failure."""
    body = json.dumps(
        {"input": text, "model": config.EMBED_MODEL, "encoding_format": "float"}
    ).encode("utf-8")
    req = urllib.request.Request(
        config.EMBED_URL, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            payload = json.load(resp)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"embedding endpoint unavailable: {exc}") from exc

    vec = np.asarray(payload["data"][0]["embedding"], dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return vec


# ---------------------------------------------------------------------------
# Persistence (called with the lock held)
# ---------------------------------------------------------------------------

def _mem_load() -> list[dict]:
    if not os.path.exists(DB_PATH):
        return []
    with open(DB_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("memories", [])


def _mem_save(memories: list[dict]) -> None:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    tmp = DB_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"memories": memories}, f, indent=2)
    os.replace(tmp, DB_PATH)  # atomic


def _vec_to_b64(vec: np.ndarray) -> str:
    return base64.b64encode(np.asarray(vec, dtype=np.float32).tobytes()).decode("ascii")


def _b64_to_vec(encoded: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(encoded), dtype=np.float32)


# ---------------------------------------------------------------------------
# Similarity calibration
# ---------------------------------------------------------------------------

_MEAN_CORPUS_PATH = str(config.MEAN_CORPUS_PATH)
_MEAN_VEC_PATH = str(config.MEAN_VEC_PATH)

_MEAN_CACHE: dict = {"key": None, "vec": None}  # in-process mu cache


def _mean_vec() -> np.ndarray:
    """L2-normalized reference vector for the anisotropy direction: the shared
    component that inflates every raw cosine toward a constant.

    The preferred source is a fixed corpus of generic sentences
    (MEAN_CORPUS_PATH): a fixed mu keeps scores stable as the database grows
    and does not let the memory contents themselves define the zero point. The
    derived mu is persisted to MEAN_VEC_PATH and reused whenever the corpus
    file is unchanged (cache key: line count + mtime). If the corpus file is
    missing, this falls back to the mean of the stored embeddings, invalidated
    whenever any embedding changes.
    """
    if os.path.exists(_MEAN_CORPUS_PATH):
        with open(_MEAN_CORPUS_PATH, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        key = f"corpus:{len(lines)}:{os.path.getmtime(_MEAN_CORPUS_PATH)}"
        if _MEAN_CACHE["key"] == key and _MEAN_CACHE["vec"] is not None:
            return _MEAN_CACHE["vec"]

        if os.path.exists(_MEAN_VEC_PATH):  # try the persisted mu first
            try:
                with open(_MEAN_VEC_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("key") == key:
                    mu = np.asarray(data["mu"], dtype=np.float32)
                    _MEAN_CACHE["key"] = key
                    _MEAN_CACHE["vec"] = mu
                    return mu
            except (OSError, ValueError, KeyError):
                pass  # missing or stale cache: recompute below

        if lines:
            E = np.stack([_embed(s) for s in lines])
            mu = E.mean(axis=0)
            norm = float(np.linalg.norm(mu))
            if norm > 0:
                mu = mu / norm
                os.makedirs(os.path.dirname(_MEAN_VEC_PATH), exist_ok=True)
                tmp = _MEAN_VEC_PATH + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump({"key": key, "mu": [float(x) for x in mu]}, f)
                os.replace(tmp, _MEAN_VEC_PATH)
                _MEAN_CACHE["key"] = key
                _MEAN_CACHE["vec"] = mu
                return mu

    # fallback: estimate mu from the stored embeddings (content-invalidated)
    with _LOCK:
        memories = _mem_load()
    digest = hashlib.blake2b(digest_size=16)
    for mem in memories:
        digest.update(str(mem.get("id", "")).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(mem.get("embedding", "")).encode("utf-8"))
        digest.update(b"\1")
    key = f"db:{len(memories)}:{digest.hexdigest()}"
    if _MEAN_CACHE["key"] == key and _MEAN_CACHE["vec"] is not None:
        return _MEAN_CACHE["vec"]
    if not memories:
        return np.zeros(1, dtype=np.float32)
    M = np.stack([_b64_to_vec(m["embedding"]) for m in memories])
    mu = M.mean(axis=0)
    norm = float(np.linalg.norm(mu))
    mu = mu / norm if norm > 0 else mu
    _MEAN_CACHE["key"] = key
    _MEAN_CACHE["vec"] = mu
    return mu


def _center(v: np.ndarray) -> np.ndarray:
    """Remove the shared anisotropy component from `v`, then renormalize."""
    mu = _mean_vec()
    if mu.size == 0 or not float(np.dot(mu, mu)):
        return v  # degenerate: no reference available, fall back to raw
    w = v - float(np.dot(v, mu)) * mu
    norm = float(np.linalg.norm(w))
    return w / norm if norm > 0 else v


def _cossim(u: np.ndarray, v: np.ndarray) -> float:
    """Mean-centered cosine similarity: project the shared component out of
    both vectors, then take the cosine. Yields ~0 for unrelated text and
    exactly 1.0 for an identical pair, so no empirical floor constant is
    needed. Raises ValueError on a zero vector.
    """
    if u.shape == v.shape and np.array_equal(u, v):
        return 1.0
    cu, cv = _center(u), _center(v)
    denom = float(np.linalg.norm(cu)) * float(np.linalg.norm(cv))
    if denom == 0.0:
        raise ValueError("zero vector -> cosine similarity undefined")
    return float(np.clip(float(np.dot(cu, cv)) / denom, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Result helpers (never leak the embedding to callers)
# ---------------------------------------------------------------------------

def _mem_result_id_only(mem: dict) -> dict:
    return {"id": mem["id"]}


def _mem_result_with_key(mem: dict, score: Optional[float] = None) -> dict:
    out = {"id": mem["id"], "key": mem["key"]}
    if score is not None:
        out["score"] = round(score, 3)
    return out


def _mem_result_with_value(mem: dict, score: Optional[float] = None) -> dict:
    out = {"id": mem["id"], "value": mem.get("value")}
    if score is not None:
        out["score"] = round(score, 3)
    return out


def _mem_result_full(mem: dict, score: Optional[float] = None) -> dict:
    out = {"id": mem["id"], "key": mem["key"], "value": mem.get("value")}
    if score is not None:
        out["score"] = round(score, 3)
    return out


def _semantic_search(query: str, round_n: Optional[int] = 3) -> list[dict]:
    """Semantic search: return a list of results `{id, key, score}`, where
    `score` is the mean-centered cosine similarity in [0, 1]."""
    _round_n = round_n if isinstance(round_n, int) else 3

    if not (query and query.strip()):
        raise ValueError("no query provided")

    qvec = _embed(query.strip())

    with _LOCK:
        memories = [mem for mem in _mem_load() if not str(mem["id"]).startswith("__")]
        # NOTE: ids beginning with "__" are reserved/system records; they do
        # not surface in semantic search and are recallable by ID only.

    if not memories:
        return []

    results = []
    for mem in memories:
        kvec = _b64_to_vec(mem["embedding"])
        results.append({
            "id": mem["id"],
            "key": mem["key"],
            "score": round(_cossim(kvec, qvec), _round_n),
        })
    return results


def memory_count() -> int:
    """Number of stored memories (including reserved records)."""
    with _LOCK:
        return len(_mem_load())


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@serve.tool
def cossim(a: str, b: str) -> dict:
    """Return the mean-centered cosine similarity of two strings, embedded via
    the local endpoint.

    Approaches 1.0 for an exact match and 0.0 for unrelated text. The shared
    anisotropy is approximately projected out, but the embedding model is
    small and may not be perfectly self-consistent, so treat this as a guide.

    Params:
    - `a: str`: first text
    - `b: str`: second text
    """
    if not (a and a.strip()):
        return tool_failure(msg="no text provided for `a`")
    if not (b and b.strip()):
        return tool_failure(msg="no text provided for `b`")

    _round_n = 3

    try:
        va = _embed(a.strip())
        vb = _embed(b.strip())
    except RuntimeError as exc:
        return tool_failure(msg=str(exc))

    try:
        score = _cossim(va, vb)
    except ValueError as exc:
        return tool_failure(msg=str(exc))

    return tool_success(result=round(score, _round_n))


@serve.tool
def mem_create(key: str, value: str) -> dict:
    """Create a new memory.

    Params:
    - `key: str`: semantic key used for embedding search + recall
      (e.g. 3-4 related keywords)
    - `value: str`: the full plaintext / Markdown content payload
    """
    if not (key and key.strip()):
        return tool_failure(msg="no key provided")
    if not (value and value.strip()):
        return tool_failure(msg="no value provided")

    vec = _embed(key.strip())

    mem = {
        "id": _get_id(),
        "key": key.strip(),
        "value": value.strip(),
        "embedding": _vec_to_b64(vec),
    }

    with _LOCK:
        memories = _mem_load()
        memories.append(mem)
        _mem_save(memories)

    return tool_success(result=_mem_result_id_only(mem))


@serve.tool
def mem_query(query: str) -> dict:
    """Search for memories whose keys most closely match the given semantic
    query string.

    Params:
    - `query: str`: 5-6 keywords or short phrases
    """
    results = [r for r in _semantic_search(query) if r["score"] >= ABS_MIN_SIM]
    if not results:
        return tool_failure(msg="no relevant memories for this query; try another?")
    return tool_success(result=sorted(results, key=lambda r: r["score"], reverse=True))


@serve.tool
def mem_recall(mem_id: str) -> dict:
    """Return the full content of the memory with the given `mem_id`."""
    with _LOCK:
        memories = _mem_load()
    for mem in memories:
        if mem["id"] == mem_id:
            return tool_success(result=_mem_result_with_value(mem))
    return tool_failure(result={"id": mem_id}, msg="not found")


@serve.tool
def mem_rm(mem_id: str) -> dict:
    """Delete the memory with the given `mem_id`. Returns a status dict."""
    with _LOCK:
        memories = _mem_load()
        for i, mem in enumerate(memories):
            if mem["id"] == mem_id:
                removed = memories.pop(i)
                _mem_save(memories)
                return tool_success(result={"id": mem_id, "key": removed["key"]}, msg="deleted")
        return tool_failure(result={"id": mem_id}, msg="not found")


@serve.tool
def mem_replace(mem_id: str, key: Optional[str] = None, value: Optional[str] = None) -> dict:
    """Replace the key and/or value of an existing memory, keeping the same ID.

    If `key` or `value` is not specified, the respective field is not updated.
    """
    update_k = False
    if key is not None:
        if key.strip():
            update_k = True
        else:
            return tool_failure(msg="key must not be empty (if not None)")

    update_v = False
    if value is not None:
        if value.strip():
            update_v = True
        else:
            return tool_failure(msg="value must not be empty (if not None)")

    if not (update_k or update_v):
        return tool_success(msg="no-op")

    with _LOCK:
        memories = _mem_load()
        for mem in memories:
            if mem["id"] == mem_id:
                if update_k:
                    mem["key"] = key.strip()
                    mem["embedding"] = _vec_to_b64(_embed(key.strip()))
                if update_v:
                    mem["value"] = value.strip()
                _mem_save(memories)
                return tool_success(result=_mem_result_with_key(mem))
        return tool_failure(result={"id": mem_id}, msg="not found")


@serve.tool
def n_mem() -> dict:
    """Return the total number of stored memories."""
    return tool_success(result={"n": memory_count()})


@serve.tool
def mem_recall_all(include_keys: bool = False, include_values: bool = False) -> dict:
    """Return the full content of all stored memories.

    WARNING: If `include_values = True`, the result may be enormous. Try keys
    only first.
    """
    if include_keys:
        _func = _mem_result_full if include_values else _mem_result_with_key
    else:
        _func = _mem_result_with_value if include_values else _mem_result_id_only

    with _LOCK:
        # NOTE: reserved records (ids starting with "__") are hidden.
        memories = [mem for mem in _mem_load() if not str(mem["id"]).startswith("__")]

    return tool_success(result={
        "n": len(memories),
        "memories": [_func(mem) for mem in memories],
    })