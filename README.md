# mcp-agent

A local MCP server that gives an AI agent a practical toolkit: persistent
semantic memory, web search and fetch, math and number theory, linear
programming, and optional outsourcing to a frontier model. It ships with a
small web UI for browsing and editing the memory by hand.

Everything runs on your machine. No accounts, no cloud, no telemetry. The
agent persona lives in a plain `persona.md` you can edit.

```
agent  <-->  MCP (HTTP)  <-->  mcp-agent  <-->  local embeddings endpoint
                                      |
                                      +--> memory DB (data/memories/db.json)
```

## What's in the box

| Module | Tools |
| --- | --- |
| `mem_tools` | `mem_create`, `mem_query`, `mem_recall`, `mem_replace`, `mem_rm`, `mem_recall_all`, `n_mem`, `cossim` |
| `web_tools` | `web_search`, `web_fetch` |
| `math_tools` | `eval` (sandboxed), `is_prime`, `matmul`, `softmax`, `softmax_n`, `geomean`, `factors`, `gcd`/`lcm`, `cofactors`, `binary_decomposition`, `binary_composition` |
| `lp_tools` | `lp_solve`, `lp_simplex_trace`, `lp_validate_solution` |
| `gemini_tools` | `consult_gemini`, `gemini_usage_report`, `gemini_key_status` (optional) |
| `utils` | `datetime`, `random_hex`, `get_key`, `get_uuid`, `flip_coin`, `roll_d`, `roll_nd`, `say`, `sleep`, `wait`, `do_nothing` |
| `sys_tools` | `shell_execute`, `read_file` (present but **disabled by default**, see below) |

Two MCP resources are exposed:

- `system://policy` : the agent persona / operating instructions (from `persona.md`).
- `system://info` : server name, versions, platform, memory count.

## Requirements

- Python 3.10+ (tested on 3.12 and 3.15)
- A local **embeddings endpoint** that speaks the OpenAI `/v1/embeddings` API.
  This is what powers memory search. The server starts without it, but the
  memory tools will fail until one is reachable.

## Quick start

```sh
# 1. stand up an embeddings endpoint (example with llama.cpp)
llama-server --embeddings --port 9000 -m /path/to/embedding-model.gguf

# 2. start the MCP server (creates .venv and installs deps on first run)
./run.sh
```

The server listens on `http://127.0.0.1:8000/mcp`.

To browse and edit memories by hand:

```sh
./run-webui.sh    # opens the memUI on http://127.0.0.1:8081
```

memUI takes an automatic snapshot of the database into
`data/memories/snapshots/` before every change.

## Connecting a client

The server speaks MCP over Streamable HTTP. Point any MCP client that supports
the HTTP transport at:

```
http://127.0.0.1:8000/mcp
```

At session start, have the agent read the `system://policy` resource to pick up
its persona and operating instructions.

## The embeddings endpoint

Memory keys are embedded against an OpenAI-compatible endpoint. Defaults (all
overridable, see below):

- URL: `http://127.0.0.1:9000/v1/embeddings`
- Model label sent: `text-embedding` (most local servers ignore or accept this
  as a name; point it at whatever model you loaded)

llama.cpp is one option. Any server implementing `POST /v1/embeddings` with an
OpenAI-style response works. If you don't have one yet, the rest of the server
is fully usable; only the memory tools need it.

## Configuration

Everything is configurable via environment variables. Defaults live in
`mcp_agent/config.py`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MCP_AGENT_HOST` | `127.0.0.1` | MCP server bind host |
| `MCP_AGENT_PORT` | `8000` | MCP server port |
| `MCP_AGENT_WEBUI_HOST` | `127.0.0.1` | memUI bind host |
| `MCP_AGENT_WEBUI_PORT` | `8081` | memUI port |
| `MCP_AGENT_EMBED_URL` | `http://127.0.0.1:9000/v1/embeddings` | embeddings endpoint |
| `MCP_AGENT_EMBED_MODEL` | `text-embedding` | model label for embeddings |
| `MCP_AGENT_DATA_DIR` | `<repo>/data` | runtime state (DB, ledger, snapshots) |
| `MCP_AGENT_MEAN_CORPUS` | `<repo>/corpus/mean_corpus.txt` | calibration corpus |
| `MCP_AGENT_PERSONA` | `<repo>/persona.md` | persona / policy file |
| `MCP_AGENT_MIN_SIM` | `0.5` | search similarity floor |
| `MCP_AGENT_NAME` | `mcp-agent` | server name advertised to clients |
| `GEMINI_API_KEY` | (unset) | key for `consult_gemini`; falls back to `data/gemini_api_key` |

Runtime state (memory DB, Gemini usage ledger, calibration cache, snapshots) is
written under `data/` and is gitignored. It is created on first use.

## Notes and design choices

- **Similarity is mean-centered.** Raw cosine similarity between embeddings is
  inflated by a shared "anisotropy" component, so everything looks somewhat
  similar. The memory system subtracts a reference mean vector (derived from
  `corpus/mean_corpus.txt`, cached in `data/memories/mean_vec.json`) before
  comparing, so unrelated text scores near 0 and matches near 1. If the corpus
  is missing, it falls back to estimating the mean from stored embeddings.
- **Reserved memory ids.** Memories whose id starts with `__` are hidden from
  semantic search and recallable by id only. The shipped database is empty;
  this is just a reserved namespace.
- **Shell / file tools are off by default.** `sys_tools.py` contains
  `shell_execute` and `read_file`, but their `@serve.tool` decorators are
  commented out. Most agent harnesses provide their own shell and file tools,
  and exposing arbitrary shell execution through an MCP server is a real
  security footgun. Uncomment them only if you understand the implications.
- **Gemini outsourcing is optional.** `consult_gemini` calls a frontier model
  and costs real money per call; usage is tracked in `data/gemini_usage.json`.
  The server runs fine without a key or without the `google-genai` package.

## Project layout

```
mcp-agent/
├── persona.md              # the agent persona / policy (edit me)
├── requirements.txt
├── run.sh                  # bootstrap + start the MCP server
├── run-webui.sh            # bootstrap + start the memory browser
├── mcp_agent/              # the MCP server package
│   ├── config.py           # paths, ports, model names (single source of truth)
│   ├── core.py             # shared FastMCP instance + result helpers
│   ├── server.py           # entry point (python -m mcp_agent)
│   ├── resources.py        # system://policy and system://info
│   ├── mem_tools.py        # semantic memory store
│   ├── web_tools.py        # DuckDuckGo search + page fetch
│   ├── math_tools.py       # math / number theory / linear algebra
│   ├── lp_tools.py         # linear programming (HiGHS + simplex + validator)
│   ├── gemini_tools.py     # optional frontier-model outsourcing
│   ├── sys_tools.py        # shell / file tools (disabled by default)
│   └── utils.py            # misc small tools
├── webui/
│   ├── server.py           # memUI (Starlette app)
│   └── index.html          # memUI frontend
├── corpus/
│   └── mean_corpus.txt     # generic sentences for similarity calibration
└── data/                   # runtime state (gitignored, created on first use)
```

## License

MIT. See `LICENSE`.