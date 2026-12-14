# gemini_tools.py
#
# Outsource hard questions to a bigger model (Gemini) via Google's Gemini API,
# using the `google-genai` SDK's Interactions API. This is optional: the rest
# of the server works without it.
#
# Auth: the API key is read from, in order:
#   1. the GEMINI_API_KEY environment variable
#   2. the first line of the key file (default: <data>/gemini_api_key, chmod 600)
#
# NEEDS PACKAGES: `pip install google-genai`

import json
import os
import tempfile
import time
from typing import Optional

from . import config
from .core import serve, tool_success, tool_failure
from .utils import exception_to_str

DEFAULT_MODEL = os.environ.get("MCP_AGENT_GEMINI_MODEL", "gemini-4-neon")

# Per-file cap for attach_files (256 KiB).
MAX_FILE_BYTES = 256 * 1024

KEY_FILE = config.GEMINI_KEY_FILE

# Persistent usage ledger: cumulative estimated cost of all consult_gemini
# calls (plus any manually seeded baseline), in USD. The file holds
# {"baseline_usd": <prior usage before tracking>, "calls": [ ... ]} where each
# call entry is {"ts", "model", "input_tokens", "output_tokens",
# "thought_tokens", "est_cost_usd"}.
USAGE_FILE = config.GEMINI_USAGE_FILE


def _load_usage() -> dict:
    """Load the usage ledger, creating it (with zero baseline) if absent."""
    try:
        data = json.loads(USAGE_FILE.read_text())
        if not isinstance(data, dict):
            raise ValueError("ledger is not a JSON object")
        data.setdefault("baseline_usd", 0.0)
        calls = data.get("calls")
        if not isinstance(calls, list):
            calls = []
        data["calls"] = calls
        return data
    except (OSError, ValueError, json.JSONDecodeError):
        return {"baseline_usd": 0.0, "calls": []}


def _save_usage(data: dict) -> None:
    """Atomically write the usage ledger."""
    USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(USAGE_FILE.parent), prefix=".gemini_usage_")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, USAGE_FILE)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _usage_totals(data: dict) -> dict:
    """Compute cumulative cost stats from a ledger dict."""
    calls = data.get("calls", [])
    tracked = 0.0
    for c in calls:
        try:
            tracked += float(c.get("est_cost_usd") or 0.0)
        except (TypeError, ValueError):
            pass
    baseline = float(data.get("baseline_usd") or 0.0)
    return {
        "baseline_usd": round(baseline, 6),
        "tracked_usd": round(tracked, 6),
        "total_usd": round(baseline + tracked, 6),
        "num_calls": len(calls),
        "ledger_file": str(USAGE_FILE),
    }


def _record_usage(model: str, in_tok, out_tok, thought_tok, est_cost) -> dict:
    """Append one consult to the ledger and return the updated totals dict."""
    data = _load_usage()
    data["calls"].append({
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": model,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thought_tokens": thought_tok,
        "est_cost_usd": est_cost,
    })
    _save_usage(data)
    return _usage_totals(data)


# Thinking levels accepted for `thinking_level` (case-insensitive), passed to
# the Interactions API as generation_config.thinking_level.
_THINKING_LEVELS = ("low", "medium", "high", "xhigh")

# Standard-tier pricing (USD per 1M tokens), for the cost estimate returned.
# Adjust these if you use a different model / pricing tier.
_PRICE_INPUT_PER_M = 3.00
_PRICE_OUTPUT_PER_M = 15.00

_client = None


def _api_key() -> Optional[str]:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text().split("\n", 1)[0].strip()
    return key or None


def _read_text_attachment(path_str: str) -> tuple[str, str]:
    """Validate and read one attach_files entry as text.

    Returns (expanded_path, text). Raises ValueError on missing files,
    directories, files larger than MAX_FILE_BYTES, or binary content."""
    if not isinstance(path_str, str) or not path_str.strip():
        raise ValueError("attach_files entries must be non-empty path strings")
    path = os.path.expanduser(path_str.strip())
    if not os.path.exists(path):
        raise ValueError(f"attached file not found: {path_str!r}")
    if not os.path.isfile(path):
        raise ValueError(f"attached file is not a regular file: {path_str!r}")
    size = os.path.getsize(path)
    if size > MAX_FILE_BYTES:
        raise ValueError(
            f"attached file too large: {path_str!r} is {size} bytes "
            f"(max {MAX_FILE_BYTES} = 256 KiB)"
        )
    with open(path, "rb") as f:
        raw = f.read()
    if b"\x00" in raw:
        raise ValueError(f"attached file appears binary (NUL bytes): {path_str!r}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"attached file is not valid UTF-8 text: {path_str!r}")
    return path, text


def _get_client():
    global _client
    if _client is None:
        key = _api_key()
        if key is None:
            raise RuntimeError(
                "no Gemini API key found; set GEMINI_API_KEY or write it to "
                f"{KEY_FILE}"
            )
        from google import genai
        _client = genai.Client(api_key=key)
    return _client


@serve.tool
def consult_gemini(
    prompt: str,
    system: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    thinking_level: str = "medium",
    max_output_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    timeout: int = 300,
    continue_from: Optional[str] = None,
    attach_files: Optional[list[str]] = None,
) -> dict:
    """Outsource a hard question to a frontier model (Gemini) on Google's API.

    Sends `prompt` to the Gemini API (Interactions API, canonical SDK
    `google-genai`) and returns the model's final text output plus token usage
    and an estimated cost. Use this when a question needs a frontier-scale
    model rather than local compute.

    THIS TOOL COSTS THE USER REAL MONEY ON EVERY CALL.
    THEREFORE, USE THIS TOOL SPARINGLY, BEING MINDFUL OF CONTEXT USAGE
    (INPUT+THINKING+OUTPUT).

    Args:
        prompt:             The question or task to send to Gemini.
        system:             Optional system instruction (persona, constraints,
                            output format, ...).
        model:              Model code.
        thinking_level:     One of ``low|medium|high|xhigh`` (case-insensitive).
                            Thinking tokens are billed as output tokens.
        max_output_tokens:  Cap on generated tokens (thinking included).
        temperature:        Sampling temperature; omit for the API default.
        timeout:            Max seconds to wait for the response (default 300).
        continue_from:      Interaction id of a previous consult to continue
                            as a follow-up turn (server-side conversation
                            state). Omit for a fresh conversation.
        attach_files:       Optional list of file paths to attach as text.
                            Each file must be a regular file, no larger than
                            256 KiB, and valid non-binary UTF-8 text.

    Returns:
        On success:
            status:        ``"success"``
            result:        ``{text, status, model, interaction_id,
                            usage: {...}, est_cost_usd, cumulative: {...}}``
        On failure:
            status:        ``"failure: <reason>"``"""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    gen_config: dict = {}
    level = (thinking_level or "high").strip().lower()
    if level in ("off", "none"):
        raise ValueError("thinking cannot be turned off; use 'low'")
    if level not in _THINKING_LEVELS:
        raise ValueError(
            "thinking_level must be one of low|medium|high|xhigh, got " + repr(thinking_level)
        )
    gen_config["thinking_level"] = level
    if max_output_tokens is not None:
        if not isinstance(max_output_tokens, int) or isinstance(max_output_tokens, bool) or max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        gen_config["max_output_tokens"] = max_output_tokens
    if temperature is not None:
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or not (0.0 <= float(temperature) <= 2.0):
            raise ValueError("temperature must be a number in [0, 2]")
        gen_config["temperature"] = float(temperature)

    if attach_files is None:
        input_: object = prompt
    else:
        if not isinstance(attach_files, list):
            raise ValueError("attach_files must be a list of path strings")
        blocks: list[dict] = [
            {"type": "user_input", "content": [{"type": "text", "text": prompt}]}
        ]
        for fp in attach_files:
            path, text = _read_text_attachment(fp)
            blocks.append({
                "type": "user_input",
                "content": [{"type": "text",
                             "text": f"[Attached file: {path}]\n{text}\n[End of attached file]"}],
            })
        input_ = blocks

    kwargs: dict = {
        "model": model or DEFAULT_MODEL,
        "input": input_,
        "timeout": max(1, int(timeout)),
    }
    if system:
        kwargs["system_instruction"] = system
    if gen_config:
        kwargs["generation_config"] = gen_config
    if continue_from:
        if not isinstance(continue_from, str) or not continue_from.strip():
            raise ValueError("continue_from must be a non-empty string")
        kwargs["previous_interaction_id"] = continue_from.strip()

    try:
        client = _get_client()
        interaction = client.interactions.create(**kwargs)
    except Exception as exc:
        return tool_failure(msg=exception_to_str(exc))

    status = str(getattr(interaction, "status", "") or "")
    text = getattr(interaction, "output_text", None)

    # Surface platform-side errors even when a status field exists.
    errors = getattr(interaction, "errors", None)
    if errors:
        detail = "; ".join(str(e) for e in errors)
        return tool_failure(
            result={"interaction_id": getattr(interaction, "id", None)},
            msg=f"interaction status={status or 'unknown'}; errors: {detail}",
        )

    usage = getattr(interaction, "usage", None)
    in_tok = getattr(usage, "total_input_tokens", None) if usage else None
    out_tok = getattr(usage, "total_output_tokens", None) if usage else None
    tot_tok = getattr(usage, "total_tokens", None) if usage else None
    thought_tok = getattr(usage, "total_thought_tokens", None) if usage else None
    est_cost = None
    if in_tok is not None or out_tok is not None:
        # Thinking tokens are billed at the output rate and reported as a
        # separate usage field, so billable output = output + thought.
        billable_out = (out_tok or 0) + (thought_tok or 0)
        est_cost = round(
            (in_tok or 0) * _PRICE_INPUT_PER_M / 1e6
            + billable_out * _PRICE_OUTPUT_PER_M / 1e6,
            6,
        )

    totals = None
    if est_cost is not None:
        totals = _record_usage(kwargs["model"], in_tok, out_tok, thought_tok, est_cost)

    if text is None and "completed" not in status.lower():
        return tool_failure(
            result={"interaction_id": getattr(interaction, "id", None), "status": status},
            msg=f"interaction ended with status={status or 'unknown'} and no output text",
        )

    return tool_success(result={
        "text": text,
        "status": status,
        "model": kwargs["model"],
        "interaction_id": getattr(interaction, "id", None),
        "usage": {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "thought_tokens": thought_tok,
            "total_tokens": tot_tok,
        },
        "est_cost_usd": est_cost,
        "cumulative": totals,
    })


@serve.tool
def gemini_usage_report() -> dict:
    """Report persistent cumulative Gemini API usage: baseline (seeded by hand
    for pre-tracking spend) plus every consult_gemini call logged to the usage
    ledger, in USD."""
    return tool_success(result=_usage_totals(_load_usage()))


@serve.tool
def gemini_key_status() -> dict:
    """Report whether a Gemini API key is configured, and from where."""
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return tool_success(msg="GEMINI_API_KEY set in environment")
    if KEY_FILE.exists():
        return tool_success(msg=f"key file present: {KEY_FILE}")
    return tool_failure(
        msg="no Gemini API key found; set GEMINI_API_KEY or write it to "
            f"{KEY_FILE}"
    )