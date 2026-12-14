# resources.py -- MCP resources: server info + the agent persona/policy.
#
# FastMCP ref: https://gofastmcp.com/docs/servers/resources.md
#
# The `system://policy` resource is the conventional place an agent looks for
# its operating instructions at session start. Here it serves the contents of
# persona.md, so the persona lives as a plain, editable file rather than being
# baked into the code or seeded into the memory database.

import datetime
import os
import platform
import sys

import fastmcp

from . import config
from .core import CORE_NAME, serve
from .mem_tools import memory_count


@serve.resource("system://info", mime_type="application/json")
def server_info() -> dict:
    return {
        "name": CORE_NAME,
        "fastmcp": fastmcp.__version__,
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.machine()}",
        "cwd": os.getcwd(),
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "memory_count": memory_count(),
    }


@serve.resource("system://policy", mime_type="application/json")
def system_policy() -> dict:
    """Serve the agent persona / policy from persona.md."""
    try:
        content = config.PERSONA_PATH.read_text(encoding="utf-8")
    except OSError as exc:
        content = f"(persona file not found: {config.PERSONA_PATH}: {exc})"
    return {
        "agent": CORE_NAME,
        "datetime": datetime.datetime.now().strftime("[%Y-%m-%d %a %l:%M %p]"),
        "policy": content,
    }