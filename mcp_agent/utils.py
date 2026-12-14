# utils.py
#
# Small shared helpers plus the handful of "misc" tools that don't belong to
# math / web / shell / lp / memory.

import datetime as dt
import os
import secrets
import subprocess
import sys
import time
import uuid as _uuid
from typing import Literal, Optional, Union

from .core import serve, tool_failure, tool_success


@serve.tool
def datetime() -> str:
    """Timestamp for the current date and time."""
    return dt.datetime.now().strftime("[%Y-%m-%d %a %l:%M %p]")


def isnum(obj: object) -> bool:
    return not isinstance(obj, bool) and isinstance(obj, int | float)


def exception_to_str(exc: Exception) -> str:
    """Render an exception as ``ExceptionType: message``."""
    return f"{type(exc).__name__}: {exc}"


@serve.tool
def random_hex(n: int) -> str:
    """Generate a random hexadecimal string representing `n` bytes."""
    if not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    return os.urandom(n).hex()


@serve.tool
def get_key(n_per_part: int = 4, n_parts: int = 4) -> str:
    """Generate a random alphabetical key in the format `XXXX-XXXX-...-XXXX`.

    Args:
        n_per_part: number of letters per part (default: 4)
        n_parts:    number of parts separated by hyphens (default: 4)

    Returns:
        String like `ABCD-EFGH-IJKL-MNOP`."""
    if not isinstance(n_per_part, int) or isinstance(n_per_part, bool) or n_per_part < 1:
        raise ValueError("n_per_part must be a positive integer")
    if not isinstance(n_parts, int) or isinstance(n_parts, bool) or n_parts < 1:
        raise ValueError("n_parts must be a positive integer")

    result = []
    for _ in range(n_parts):
        chars = []
        while len(chars) < n_per_part:
            byte = os.urandom(1)[0]
            if byte < 234:  # 26 * 9 = 234; reject [234, 255] to keep uniform
                chars.append(chr(byte % 26 + 65))
        result.append("".join(chars))
    return "-".join(result)


@serve.tool
def get_uuid() -> str:
    """Generate a random UUIDv4."""
    return str(_uuid.uuid4())


@serve.tool
def flip_coin() -> str:
    """Return `heads` or `tails`."""
    return "heads" if secrets.choice([True, False]) else "tails"


@serve.tool
def roll_d(d: int) -> int:
    """Roll a `d`-sided die."""
    if not isinstance(d, int) or isinstance(d, bool):
        raise TypeError("d must be an integer")
    if d < 1:
        raise ValueError("d must be at least 1")
    return secrets.randbelow(d) + 1


@serve.tool
def roll_nd(n: int, d: int, ret: Literal["list", "sum"]) -> Union[list, int]:
    """Roll `n`x `d`-sided die, return list or sum of results."""
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError("n must be an integer")
    if n < 0:
        raise ValueError("n must be non-negative")
    results = [roll_d(d) for _ in range(n)]
    if ret.lower() == "sum":
        return sum(results)
    return results


@serve.tool
def say(msg: str) -> dict:
    """Speak `msg` aloud using the macOS `say` command.

    Only available on macOS; returns a failure on other platforms."""
    if sys.platform != "darwin":
        return tool_failure(msg=f"say is only available on macOS (running {sys.platform})")
    try:
        ret = subprocess.call(["say", msg], timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return tool_failure(msg=exception_to_str(exc))
    if ret != 0:
        return tool_failure(msg=f"say exited with status {ret}")
    return tool_success(msg="done")


@serve.tool
def sleep(n: int) -> dict:
    """Sleep for `n` seconds, then return. Same as wait."""
    time.sleep(n)
    return tool_success(msg=f"done; slept for {n}s")


@serve.tool
def wait(n: int) -> dict:
    """Wait for `n` seconds, then return. Same as sleep."""
    time.sleep(n)
    return tool_success(msg=f"done; waited for {n}s")


@serve.tool
def do_nothing() -> dict:
    """Do nothing, return success. Useful as a no-op / heartbeat."""
    return tool_success(msg="nothing done")