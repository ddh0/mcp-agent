# sys_tools.py
#
# Shell execution and file reading.
#
# These two tools are DISABLED by default (the @serve.tool decorators are
# commented out). Most MCP clients and agent harnesses already provide their
# own shell and file tools, and handing an LLM arbitrary shell access through
# an MCP server is a real security footgun, so this server does not expose
# them out of the box.
#
# If you want them, uncomment the two @serve.tool decorators below and review
# the security implications for your deployment before doing so.

import os
import signal as _signal
import subprocess as _subprocess
from typing import Optional

from .core import serve


# @serve.tool
def shell_execute(
    command: str,
    cwd: Optional[str] = None,
    timeout: int = 30,
    max_output_bytes: int = 16384,
    env: Optional[dict[str, str]] = None,
) -> dict:
    """Execute a shell command on the host machine and return its output.

    Runs `command` via `/bin/sh -c` with a configurable working directory,
    timeout, and output size limit.

    Args:
        command:          Shell command(s) to execute (e.g. ``"ls -la"``).
        cwd:              Working directory for the subprocess. Optional,
                          inherits server CWD if omitted.
        timeout:          Max seconds to wait before sending SIGKILL to the
                          process tree (default 30). Truncated to an integer.
        max_output_bytes: Maximum bytes of combined stdout+stderr to capture
                          before truncating (default 16384).
        env:              Optional dict of extra environment variables merged
                          into the inherited environment.

    Returns:
        A dict with keys:

            return_code:  Process exit code (``int``); ``-999`` on timeout.
            stdout:       Captured stdout text (UTF-8, replacement chars).
            stderr:       Captured stderr text (UTF-8, replacement chars).
            timed_out:    ``True`` if the process was killed due to timeout.
            truncated:    ``True`` if output was capped at ``max_output_bytes``.

    Raises:
        TypeError:  If ``command`` is not a string.
        ValueError: If ``command`` is empty after stripping."""
    if not isinstance(command, str):
        raise TypeError(f"command must be a string, got {type(command).__name__}")

    command = command.strip()
    if not command:
        raise ValueError("command must not be empty")

    _cwd: Optional[str] = cwd
    if _cwd is not None and not _cwd.strip():
        _cwd = None

    _env = None
    if env:
        _env = os.environ.copy()
        _env.update(env)

    timeout_ceil = max(1, int(timeout)) if timeout is not None else None

    total_bytes = 0
    timed_out = False
    truncated = False

    try:
        proc = _subprocess.Popen(
            command,
            shell=True,
            executable="/bin/sh",
            cwd=_cwd,
            env=_env,
            stdout=_subprocess.PIPE,
            stderr=_subprocess.PIPE,
            stdin=_subprocess.DEVNULL,
            start_new_session=True,
        )

        try:
            stdout_data, stderr_data = proc.communicate(timeout=timeout_ceil)
        except _subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout_data, stderr_data = exc.stdout or b"", exc.stderr or b""
            try:
                os.killpg(proc.pid, _signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                stdout_data += proc.stdout.read() if proc.stdout else b""
            except (OSError, ValueError):
                pass
            try:
                stderr_data += proc.stderr.read() if proc.stderr else b""
            except (OSError, ValueError):
                pass
            try:
                proc.wait(timeout=5)
            except _subprocess.TimeoutExpired:
                pass

    except Exception as exc:
        return {
            "return_code": -1,
            "stdout": "",
            "stderr": f"failed to launch subprocess: {exc}",
            "timed_out": False,
            "truncated": False,
        }

    def _cap_and_decode(data: bytes) -> str:
        nonlocal total_bytes, truncated
        available = max_output_bytes - total_bytes
        if available <= 0:
            truncated = True
            return ""
        if len(data) > available:
            data = data[:available]
            truncated = True
        total_bytes += len(data)
        return data.decode("utf-8", errors="replace")

    out_text = _cap_and_decode(stdout_data or b"")
    err_text = _cap_and_decode(stderr_data or b"")

    return {
        "return_code": -999 if timed_out else (proc.returncode if proc.returncode is not None else -1),
        "stdout": out_text,
        "stderr": err_text,
        "timed_out": timed_out,
        "truncated": truncated,
    }


# @serve.tool
def read_file(
    path: str,
    n_head_bytes: int = 32768,
    n_tail_bytes: int = 32768,
) -> str:
    """Read a file, returning head and tail with a truncation marker if needed.

    Args:
        path:          Path to a file. ``~`` is expanded to the home directory.
        n_head_bytes:  Maximum bytes to take from the beginning (default 32768).
        n_tail_bytes:  Maximum bytes to take from the end (default 32768).

    Returns:
        The file contents as a string. Binary data is decoded with UTF-8,
        substituting replacement characters for invalid sequences."""
    n_head = max(0, n_head_bytes)
    n_tail = max(0, n_tail_bytes)

    path = os.path.expanduser(path)

    with open(path, "rb") as f:
        f.seek(0, 2)
        file_size = f.tell()

        if file_size <= n_head + n_tail:
            f.seek(0)
            return f.read().decode("utf-8", errors="replace")

        parts = []

        if n_head > 0:
            f.seek(0)
            parts.append(f.read(n_head).decode("utf-8", errors="replace"))

        truncated_bytes = file_size - n_head - n_tail
        parts.append(f"\n[... truncated {truncated_bytes} bytes (of {file_size} total) ...]\n")

        if n_tail > 0:
            f.seek(file_size - n_tail)
            parts.append(f.read(n_tail).decode("utf-8", errors="replace"))

        return "".join(parts)