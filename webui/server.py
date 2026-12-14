# webui/server.py -- "memUI": a small web app for browsing and editing the
# memory database by hand.
#
# Run with:  python webui/server.py   (or ./run-webui.sh)
#
# It reads and writes the same db.json the MCP server uses, takes an automatic
# snapshot before every mutation, and exposes semantic search over the same
# embeddings endpoint.

import base64
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

# Make the sibling `mcp_agent` package importable when this file is run
# directly (python webui/server.py), regardless of the current directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp_agent import config  # noqa: E402

DB_PATH = str(config.DB_PATH)
SNAPSHOT_DIR = str(config.SNAPSHOT_DIR)
INDEX = str(config.WEBUI_INDEX)

EMBED_URL = config.EMBED_URL
EMBED_MODEL = config.EMBED_MODEL
REQUEST_TIMEOUT = config.EMBED_TIMEOUT


# ---------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------

def load():
    if not os.path.exists(DB_PATH):
        return []
    with open(DB_PATH, encoding="utf-8") as f:
        return json.load(f).get("memories", [])


def save(memories):
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    tmp = DB_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"memories": memories}, f, indent=2)
    os.replace(tmp, DB_PATH)  # atomic


def backup():
    """Copy the current on-disk DB into the snapshots dir. Call BEFORE save()."""
    if not os.path.exists(DB_PATH):
        return None
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dst = os.path.join(SNAPSHOT_DIR, f"db_snapshot-{stamp}.json")
    n = 1
    while os.path.exists(dst):
        n += 1
        dst = os.path.join(SNAPSHOT_DIR, f"db_snapshot-{stamp}-{n}.json")
    shutil.copy2(DB_PATH, dst)
    return dst


def backup_names():
    if not os.path.isdir(SNAPSHOT_DIR):
        return []
    files = [f for f in os.listdir(SNAPSHOT_DIR) if f.startswith("db_snapshot-")]
    files.sort(key=lambda f: os.path.getmtime(os.path.join(SNAPSHOT_DIR, f)))
    return files[::-1]


def find(mem, mid):
    return next((m for m in mem if m.get("id") == mid), None)


def new_id():
    return base64.urlsafe_b64encode(os.urandom(9)).decode("ascii")


# ---------------------------------------------------------------------------
# embedding
# ---------------------------------------------------------------------------

def embed_vec(text):
    body = json.dumps(
        {"input": text, "model": EMBED_MODEL, "encoding_format": "float"}
    ).encode("utf-8")
    req = urllib.request.Request(
        EMBED_URL, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        payload = json.load(resp)
    vec = np.asarray(payload["data"][0]["embedding"], dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return vec


def to_b64(vec):
    return base64.b64encode(np.asarray(vec, dtype=np.float32).tobytes()).decode("ascii")


def from_b64(enc):
    return np.frombuffer(base64.b64decode(enc), dtype=np.float32)


# ---------------------------------------------------------------------------
# handlers
# ---------------------------------------------------------------------------

def err(msg, code=400):
    return JSONResponse({"ok": False, "error": str(msg)}, status_code=code)


async def index(request):
    return FileResponse(INDEX)


async def api_memories(request):
    mem = load()
    slim = [{"id": m.get("id"), "key": m.get("key", ""), "value": m.get("value", "")}
            for m in mem]
    return JSONResponse({"ok": True, "memories": slim})


async def api_edit(request):
    """Edit key and/or value of an existing memory.

    - `id`: the memory to edit
    - `key`: optional; if provided and changed, the key is re-embedded
    - `value`: optional; if provided (even empty), the value is updated
    """
    try:
        body = await request.json()
        mem = load()
        rec = find(mem, body.get("id"))
        if rec is None:
            return err("no such id")

        new_key = body.get("key")
        new_val = body.get("value")

        key_changed = False
        if new_key is not None:
            new_key = str(new_key).strip()
            if not new_key:
                return err("empty key")
            if new_key != rec.get("key", ""):
                key_changed = True

        val_changed = False
        if new_val is not None:
            new_val = str(new_val)
            if new_val != rec.get("value", ""):
                val_changed = True

        if not key_changed and not val_changed:
            return err("nothing to edit")

        # embed first if the key changed: a network failure changes nothing
        if key_changed:
            vec = to_b64(embed_vec(new_key))

        backup()
        if key_changed:
            rec["key"] = new_key
            rec["embedding"] = vec
        if val_changed:
            rec["value"] = new_val
        save(mem)
        return JSONResponse({"ok": True})
    except Exception as exc:
        return err(exc, 500)


async def api_edit_id(request):
    """Rename a memory's id. No re-embedding (ids are not embedded)."""
    try:
        body = await request.json()
        old_id = str(body.get("old_id", "")).strip()
        new_id = str(body.get("new_id", "")).strip()
        if not old_id:
            return err("no old_id")
        if not new_id:
            return err("no new_id")

        mem = load()
        rec = find(mem, old_id)
        if rec is None:
            return err("no such id")
        if old_id == new_id:
            return err("old_id == new_id")
        if find(mem, new_id) is not None:
            return err("new_id already exists")

        backup()
        rec["id"] = new_id
        save(mem)
        return JSONResponse({"ok": True})
    except Exception as exc:
        return err(exc, 500)


async def api_create(request):
    try:
        body = await request.json()
        key = str(body.get("key", "")).strip()
        if not key:
            return err("empty key")
        vec = to_b64(embed_vec(key))
        mid = new_id()
        mem = load()
        mem.append({"id": mid, "key": key,
                    "value": str(body.get("value", "")), "embedding": vec})
        backup()
        save(mem)
        return JSONResponse({"ok": True, "id": mid})
    except Exception as exc:
        return err(exc, 500)


async def api_delete(request):
    try:
        body = await request.json()
        mem = load()
        if find(mem, body.get("id")) is None:
            return err("no such id")
        backup()
        mem = [m for m in mem if m.get("id") != body.get("id")]
        save(mem)
        return JSONResponse({"ok": True})
    except Exception as exc:
        return err(exc, 500)


async def api_search(request):
    """Semantic search. Returns a score for EVERY memory, in original DB order,
    unsorted and untruncated, so the client can dim rows in place."""
    try:
        q = request.query_params.get("q", "").strip()
        if not q:
            return err("empty query")
        qv = embed_vec(q)
        out = []
        for m in load():
            enc = m.get("embedding")
            if not enc:
                continue
            score = float(np.dot(qv, from_b64(enc)))
            out.append({"id": m.get("id"), "key": m.get("key", ""),
                        "score": round(score, 4)})
        return JSONResponse({"ok": True, "results": out})
    except Exception as exc:
        return err(exc, 500)


# ---------------------------------------------------------------------------
# server
# ---------------------------------------------------------------------------

routes = [
    Route("/", index),
    Route("/api/memories", api_memories),
    Route("/api/edit", api_edit, methods=["POST"]),
    Route("/api/edit-id", api_edit_id, methods=["POST"]),
    Route("/api/create", api_create, methods=["POST"]),
    Route("/api/delete", api_delete, methods=["POST"]),
    Route("/api/search", api_search),
]

app = Starlette(routes=routes)


def main():
    if not backup_names():  # guarantee >= 1 backup exists
        backup()
    import uvicorn
    print(f"memUI serving ---- http://{config.WEBUI_HOST}:{config.WEBUI_PORT}")
    print(f"memUI using DB --- {DB_PATH}")
    uvicorn.run(app, host=config.WEBUI_HOST, port=config.WEBUI_PORT)


if __name__ == "__main__":
    main()