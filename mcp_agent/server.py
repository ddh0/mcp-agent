# server.py
#
# Local MCP server exposing memory, web-search/fetch, math, linear programming,
# and optional Gemini-outsourcing tools over HTTP.
#
# Run with:  python -m mcp_agent
# (or:       ./run.sh)
#
# The tools live in the sibling modules imported below. Importing each module
# registers its @serve.tool-decorated functions on the shared FastMCP instance
# from core, so the order of these imports doesn't matter.
#
# NEEDS PACKAGES: see requirements.txt
#   pip install -r requirements.txt
#
# ref: https://gofastmcp.com/llms.txt

from . import config
from .core import CORE_NAME, serve

# Importing each module registers its tools on the shared `serve` instance.
from . import math_tools      # math / number theory / linear algebra
from . import web_tools       # DuckDuckGo search + readable page fetch
from . import sys_tools       # shell_execute, read_file (disabled by default)
from . import lp_tools        # linear programming (HiGHS + simplex + validator)
from . import mem_tools       # vector-backed key/value memory store
from . import gemini_tools    # outsource hard questions to Gemini (optional)
from . import resources       # MCP resources (server info + persona/policy)
from . import utils           # misc helpers + small utility tools


def main() -> None:
    import os

    import uvicorn
    from starlette.middleware import Middleware
    from starlette.middleware.cors import CORSMiddleware

    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=[
                "mcp-protocol-version",
                "mcp-session-id",
                "Authorization",
                "Content-Type",
            ],
            expose_headers=["mcp-session-id"],
        )
    ]

    app = serve.http_app(middleware=middleware)

    print(f"{utils.datetime()} MCP START: {CORE_NAME}: cwd={os.getcwd()!r}")
    print(f"  endpoint: http://{config.MCP_HOST}:{config.MCP_PORT}/mcp")
    uvicorn.run(app, host=config.MCP_HOST, port=config.MCP_PORT)


if __name__ == "__main__":
    main()