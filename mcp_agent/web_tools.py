# web_tools.py
#
# DuckDuckGo search + readable page fetching.

import re
from dataclasses import dataclass
from typing import Optional
from urllib.parse import quote, unquote

import requests as _requests
from bs4 import BeautifulSoup

from .core import serve

try:
    from curl_cffi import requests as _curl_requests
    HAS_CURL_CFFI = True
except ImportError:
    HAS_CURL_CFFI = False

try:
    import trafilatura as _trafilatura
    HAS_TRAFILATURA = True
except ImportError:
    HAS_TRAFILATURA = False

try:
    # `requests` can only decode brotli if one of these is importable.
    import brotlicffi as _brotlicffi  # noqa: F401
    _HAS_BROTLI = True
except ImportError:
    try:
        import brotli as _brotli  # noqa: F401
        _HAS_BROTLI = True
    except ImportError:
        _HAS_BROTLI = False

_DDG_ENDPOINT = "https://html.duckduckgo.com/html/"

# Browser profiles tried in order for DDG search. Chrome first (most common),
# then Safari/Firefox as fallbacks if the challenge page appears.
_DDG_IMPERSONATE_CHAIN = ("chrome", "safari", "firefox")

# Full browser header set. curl_cffi adds most of these automatically via
# `impersonate=`, but DDG's anomaly detector specifically checks Sec-Fetch-*
# on the top-level navigation request, so we set them explicitly.
#
# NOTE: `Accept-Encoding` is deliberately NOT set here. Each transport
# advertises only the codings it can actually decode: curl_cffi negotiates
# brotli itself, while plain `requests` has no brotli decoder unless installed.
# Advertising `br` to a transport that cannot decode it yields an undecoded
# binary body, which then fails the challenge-page sniff and gets misread as
# an empty search.
_BROWSER_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Upgrade-Insecure-Requests": "1",
    "DNT": "1",
    "Connection": "keep-alive",
}

_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.0 Safari/605.1.15"
)


@dataclass
class SearchConfig:
    """Settings for the web-search backend."""
    provider: str = "duckduckgo"
    region: str = "us-en"
    max_results: int = 10
    timeout_seconds: int = 30


@dataclass
class FetchConfig:
    """Settings for the page-fetch tool."""
    browser_profile: str = "chrome"
    max_content_bytes: int = 32768
    timeout_seconds: int = 30


def _unwrap_ddg_url(href: str) -> str:
    """Extract the real destination from a DuckDuckGo redirect URL.

    DDG wraps every result href in::

        //duckduckgo.com/l/?uddg=<encoded>&rut=...

    Pull out and decode the ``uddg`` parameter. Also handles bare
    protocol-relative URLs and already-absolute URLs."""
    if not href:
        return ""

    m = re.search(r"[?&]uddg=([^&]+)", href)
    if m:
        return unquote(m.group(1))

    if href.startswith("//"):
        return "https:" + href

    return href


def _has_class(tag, class_name: str) -> bool:
    """Return True if a BeautifulSoup tag has *class_name* among its classes."""
    classes = tag.get("class")
    return bool(classes) and class_name in classes


def _parse_ddg_results(html: str, count: int) -> list[dict]:
    """Parse DuckDuckGo's server-rendered HTML into a list of result dicts.

    Each result dict has keys: *rank*, *title*, *url*, *displayUrl*, *snippet*.
    Sponsored (``result--ad``) entries are skipped."""
    soup = BeautifulSoup(html, "lxml")
    results: list[dict] = []

    for body in soup.find_all("div", class_="result__body"):
        if len(results) >= count:
            break

        container = body.parent
        if container and _has_class(container, "result--ad"):
            continue

        anchor = body.find("a", class_="result__a")
        if not anchor:
            continue

        title = anchor.get_text(strip=True)
        url = _unwrap_ddg_url(anchor.get("href", ""))
        if not title or not url:
            continue

        snippet_el = body.find("a", class_="result__snippet")
        snippet = snippet_el.get_text(strip=True) if snippet_el else ""

        url_el = body.find("a", class_="result__url")
        display_url = url_el.get_text(strip=True) if url_el else None
        if display_url and not display_url.strip():
            display_url = None

        results.append({
            "rank": len(results) + 1,
            "title": title,
            "url": url,
            "displayUrl": display_url,
            "snippet": snippet,
        })

    return results


def _ddg_challenge_present(html: str) -> bool:
    """Detect DuckDuckGo's anti-bot / anomaly challenge page.

    Also returns True for a body that is not decodable HTML at all (e.g. an
    undecoded brotli/gzip blob leaked through as latin-1 mojibake), so a
    transport failure surfaces as an error rather than as zero results."""
    if not html or not html.strip():
        return True

    # A decompressed HTML body is overwhelmingly printable ASCII. An undecoded
    # compressed body is mostly unprintable control bytes. Treat a high ratio
    # of replacement/control characters as "not text".
    sample = html[:4096]
    junk = sum(1 for ch in sample if ch == "\ufffd" or (ord(ch) < 0x20 and ch not in "\t\n\r\f"))
    if junk / max(len(sample), 1) > 0.02:
        return True

    lower = html.lower()
    markers = ("anomaly-modal", "anomaly_modal", "if this error persists",
               "unusual traffic", "detected unusual",
               "bots use duckduckgo", "confirm this search was made by a human",
               "select all squares containing a duck")
    return any(m in lower for m in markers)


def _http_get(
    url: str,
    *,
    timeout: int,
    impersonate: Optional[str] = None,
    extra_headers: Optional[dict] = None,
) -> str:
    """Fetch `url` and return the response body as text.

    Prefers curl_cffi with browser impersonation; falls back to plain requests
    if curl_cffi is unavailable or the request fails. Raises on non-2xx status
    when using the requests fallback."""
    headers = dict(extra_headers or {})

    if HAS_CURL_CFFI:
        try:
            kwargs: dict = dict(
                timeout=timeout,
                allow_redirects=True,
                headers=headers or None,
            )
            if impersonate:
                kwargs["impersonate"] = impersonate
            resp = _curl_requests.get(url, **kwargs)
            resp.raise_for_status()
            return resp.text
        except Exception as exc:
            print(f"curl_cffi request failed ({exc}); falling back to requests")

    fallback_headers = {
        "User-Agent": _USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        # Only advertise codings `requests` can actually decode.
        "Accept-Encoding": "gzip, deflate" if not _HAS_BROTLI else "gzip, deflate, br",
    }
    fallback_headers.update(headers)
    resp = _requests.get(url, headers=fallback_headers, timeout=timeout, allow_redirects=True)
    resp.raise_for_status()
    return resp.text


def _ddg_search_html(query: str, region: str, timeout: int) -> str:
    """Fetch DDG search HTML, trying successive browser profiles until the
    anti-bot challenge page stops appearing. Raises RuntimeError if every
    profile is blocked."""
    url = f"{_DDG_ENDPOINT}?q={quote(query)}&kl={quote(region)}"
    last_html = ""

    for profile in _DDG_IMPERSONATE_CHAIN:
        try:
            html = _http_get(
                url,
                timeout=timeout,
                impersonate=profile,
                extra_headers=_BROWSER_HEADERS,
            )
        except Exception as exc:
            print(f"DDG fetch via {profile} raised: {exc}")
            continue

        last_html = html
        if not _ddg_challenge_present(html):
            return html
        print(f"DDG anomaly detected with profile={profile}; trying next")

    # Every profile either raised or produced a challenge / undecodable body.
    if not last_html:
        raise RuntimeError(
            "DuckDuckGo returned no body for any browser profile in the "
            "fallback chain; try again later or use a different network."
        )
    if _ddg_challenge_present(last_html):
        raise RuntimeError(
            "DuckDuckGo returned an anti-bot challenge (or a non-HTML body) "
            "for every browser profile in the fallback chain; try again later "
            "or use a different network."
        )
    return last_html


def _strip_html(html: str) -> str:
    """Last-resort text extraction: strip non-content nodes, keep inner text.

    Used when trafilatura (Readability) fails to find a coherent article."""
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(
        ("script", "style", "noscript", "nav", "header", "footer", "svg", "form")
    ):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n[ \t\f\v]*(?:\n[ \t\f\v]*)+", "\n\n", text)
    return text.strip()


def search_web(query: str, count: int = 10, config: Optional[SearchConfig] = None) -> dict:
    """Search the web via DuckDuckGo's no-JavaScript HTML endpoint.

    Uses curl_cffi with a browser-profile fallback chain (chrome -> safari ->
    firefox) plus a full browser header set to avoid DDG's anomaly page.

    Returns a dict with one of these shapes::

        {"success": True,  "provider": "duckduckgo", "query": ...,
         "count": N, "results": [ {rank, title, url, displayUrl, snippet}, ... ]}

        {"success": False, "error": "<message>"}

    Args:
        query:  The search query.
        count:  Max results to return (clamped to 1-25, default 10).
        config: Optional overrides for region, timeout, max_results.

    NOTE: queries containing quotation marks are sometimes blocked. Prefer
    bare keywords and phrases.
    """
    if config is None:
        config = SearchConfig()

    query = query.strip()
    if not query:
        return {"success": False, "error": "search query must not be empty"}

    count = max(1, min(count, config.max_results))

    try:
        html = _ddg_search_html(query, config.region, config.timeout_seconds)
    except Exception as exc:
        return {"success": False, "error": f"failed to fetch search results: {exc}"}

    if _ddg_challenge_present(html):
        return {
            "success": False,
            "error": "DuckDuckGo served an anti-bot challenge page; "
                     "retry later or from a different network.",
        }

    try:
        results = _parse_ddg_results(html, count)
    except Exception as exc:
        return {"success": False, "error": f"failed to parse DDG results: {exc}"}

    # A zero-result search is a transport/block failure, not an empty index.
    # DDG's HTML endpoint always returns organic results for any non-empty
    # query, so `count == 0` means we were served something we could not parse
    # (challenge page, interstitial, or an undecoded compressed body).
    if not results:
        return {
            "success": False,
            "error": "DuckDuckGo returned no parseable results; likely an "
                     "anti-bot challenge or an unsupported response encoding. "
                     "Retry, or use web_fetch on a known URL instead.",
        }

    return {
        "success": True,
        "provider": "duckduckgo",
        "query": query,
        "count": len(results),
        "results": results,
    }


def fetch_page(
    url: str, max_bytes: Optional[int] = None, config: Optional[FetchConfig] = None
) -> dict[str, object]:
    """Fetch a web page and return its main readable text with metadata."""
    if config is None:
        config = FetchConfig()

    cap = max_bytes if (max_bytes is not None and max_bytes > 0) else config.max_content_bytes

    url = url.strip()
    if not url:
        return {"success": False, "error": "a page URL is required"}
    if not (url.startswith("http://") or url.startswith("https://")):
        return {"success": False, "error": f"{repr(url)} is not a valid HTTP(S) URL"}

    try:
        html = _http_get(
            url,
            timeout=config.timeout_seconds,
            impersonate=config.browser_profile,
            extra_headers=_BROWSER_HEADERS,
        )
    except Exception as exc:
        return {"success": False, "error": f"failed to fetch {repr(url)}: {exc}"}

    title = author = site_name = language = published = None
    readable = False
    text: Optional[str] = None

    if HAS_TRAFILATURA:
        try:
            result = _trafilatura.bare_extraction(
                html,
                with_metadata=True,
                include_comments=False,
                include_tables=True,
                include_images=False,
                include_formatting=False,
                no_fallback=False,
            )
            if result:
                def _get(obj, key):
                    return obj[key] if isinstance(obj, dict) else getattr(obj, key, None)

                text = _get(result, "text")
                title = _get(result, "title")
                author = _get(result, "author")
                site_name = _get(result, "site_name") or _get(result, "source")
                published = _get(result, "date")
                language = _get(result, "language")

                if text and text.strip():
                    readable = True
        except Exception as exc:
            print(f"trafilatura extraction failed ({exc})")

    if not text or not text.strip():
        text = _strip_html(html)
        if not text.strip():
            return {
                "success": False,
                "error": "no readable content could be extracted from the page",
            }

    truncated = False
    encoded = text.encode("utf-8")
    if len(encoded) > cap:
        encoded = encoded[:cap]
        text = encoded.decode("utf-8", errors="ignore").rstrip() + " [... truncated ...]"
        truncated = True

    return {
        "success": True,
        "url": url,
        "title": title,
        "author": author,
        "siteName": site_name,
        "published": published,
        "language": language,
        "readable": readable,
        "length": len(text.encode("utf-8")),
        "truncated": truncated,
        "text": text,
    }


@serve.tool
def web_search(query: str, count: int = 10) -> dict:
    """Search the web via DuckDuckGo.

    Returns a dict with titles, URLs, and snippets for the top results."""
    return search_web(query, count)


@serve.tool
def web_fetch(url: str, max_bytes: int = 16384) -> dict:
    """Fetch readable content from a web page.

    Returns a dict with the page text plus metadata (title, author, site
    name, etc.)."""
    return fetch_page(url, max_bytes)