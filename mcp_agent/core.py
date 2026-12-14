# core.py
#
# The single shared FastMCP instance. Every tool module imports `serve` from
# here and registers its tools with @serve.tool. Keeping the instance in its
# own tiny module is what lets the tool modules be imported by server.py
# without any circular-import games.

from typing import Optional

from fastmcp import FastMCP

from . import config

CORE_NAME = config.SERVER_NAME


def tool_failure(result: Optional[object] = None, msg: Optional[str] = None) -> dict:
    """Standard failure envelope."""
    status = f"failure: {msg}" if msg is not None else "failure"
    if result is None:
        return {"status": status}
    return {"status": status, "result": result}


def tool_success(result: Optional[object] = None, msg: Optional[str] = None) -> dict:
    """Standard success envelope."""
    status = f"success: {msg}" if msg is not None else "success"
    if result is None:
        return {"status": status}
    return {"status": status, "result": result}


# The one FastMCP instance the whole server shares.
serve = FastMCP(name=CORE_NAME)