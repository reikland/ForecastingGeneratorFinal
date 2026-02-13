from __future__ import annotations

import re
from datetime import date, datetime, timezone
from typing import Dict, List
from urllib.parse import urlparse

import requests
import streamlit as st

from text_utils import METACULUS_FAQ_URL, host_is_always_allowed, normalize_url_for_dedupe

DEFAULT_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36"
)

PAYWALL_HINTS = [
    "subscribe",
    "subscription",
    "sign in",
    "log in",
    "login",
    "metered",
    "paywall",
    "register",
    "create account",
    "you have reached your limit",
    "to continue reading",
    "subscribe now",
    "already a subscriber",
]
BOT_BLOCK_HINTS = [
    "attention required",
    "cloudflare",
    "verify you are human",
    "captcha",
    "please enable cookies",
    "unusual traffic",
    "incapsula",
    "akamai bot",
    "ddos protection",
    "robot check",
    "security check",
    "access denied",
    "enable javascript",
    "requires javascript",
]
SOFT_404_HINTS = [
    "404",
    "page not found",
    "not found",
    "sorry, we can't find",
    "sorry, we couldn’t find",
    "the page you requested cannot be found",
    "does not exist",
    "no longer available",
]
LOGIN_HOST_HINTS = ["login", "signin", "auth", "account", "subscribe", "paywall"]


def looks_like_login_redirect(final_url: str) -> bool:
    try:
        parsed = urlparse(final_url)
        host = (parsed.netloc or "").lower()
        path = (parsed.path or "").lower()
        return any(h in host for h in LOGIN_HOST_HINTS) or any(h in path for h in LOGIN_HOST_HINTS)
    except Exception:
        return False


def text_has_any_hints(text: str, hints: List[str]) -> bool:
    lower = (text or "").lower()
    return any(hint in lower for hint in hints)


def looks_like_article_page(html_snip: str) -> bool:
    lower = (html_snip or "").lower()
    return (
        ('property="og:type"' in lower and "article" in lower)
        or ('"@type"' in lower and ("newsarticle" in lower or '"article"' in lower))
        or ("datepublished" in lower and ("news" in lower or "article" in lower))
    )


def parse_datetime_any(value: str) -> datetime | None:
    if not value:
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        pass
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", raw)
    if not m:
        return None
    try:
        return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=timezone.utc)
    except Exception:
        return None


def extract_published_dt(html_snip: str) -> datetime | None:
    patterns = [
        r'property=["\']article:published_time["\']\s+content=["\']([^"\']+)["\']',
        r'name=["\']pubdate["\']\s+content=["\']([^"\']+)["\']',
        r'"datePublished"\s*:\s*"([^"]+)"',
        r'"date_published"\s*:\s*"([^"]+)"',
    ]
    for pattern in patterns:
        match = re.search(pattern, html_snip or "", flags=re.IGNORECASE)
        if not match:
            continue
        dt = parse_datetime_any((match.group(1) or "").strip())
        if dt:
            return dt
    return None


def parse_today_date(today_iso: str) -> date | None:
    try:
        return date.fromisoformat((today_iso or "").strip()[:10])
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=60 * 60)
def check_url_usable_cached(
    url: str,
    timeout_s: int,
    ua: str,
    today_iso: str,
    block_stale_articles: bool,
    max_article_age_days: int,
) -> Dict[str, str]:
    headers = {
        "User-Agent": ua,
        "Accept": "text/html,application/xhtml+xml,application/pdf,application/json;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Range": "bytes=0-65535",
    }

    response = None
    try:
        response = requests.get(url, allow_redirects=True, timeout=timeout_s, headers=headers, stream=True)
        status = int(response.status_code)
        final_url = response.url or url

        if status in (404, 410):
            return {"usable": "false", "class": "hard_fail", "status": str(status), "final_url": final_url, "reason": "not_found"}
        if 500 <= status <= 599:
            return {"usable": "false", "class": "hard_fail", "status": str(status), "final_url": final_url, "reason": "server_error"}
        if status in (401, 403):
            return {"usable": "false", "class": "soft_fail", "status": str(status), "final_url": final_url, "reason": "auth_forbidden"}
        if status == 429:
            return {"usable": "false", "class": "soft_fail", "status": str(status), "final_url": final_url, "reason": "rate_limited"}
        if status < 200 or status >= 300:
            return {"usable": "false", "class": "soft_fail", "status": str(status), "final_url": final_url, "reason": "non_2xx"}

        if looks_like_login_redirect(final_url):
            return {"usable": "false", "class": "soft_fail", "status": str(status), "final_url": final_url, "reason": "redirect_login_paywall"}

        ctype = (response.headers.get("Content-Type") or "").lower()
        is_htmlish = ("text/html" in ctype) or ("application/xhtml+xml" in ctype) or (ctype == "")

        if is_htmlish:
            try:
                body = response.raw.read(65536, decode_content=True).decode(errors="ignore")
            except Exception:
                body = ""

            if text_has_any_hints(body, SOFT_404_HINTS):
                return {"usable": "false", "class": "hard_fail", "status": str(status), "final_url": final_url, "reason": "soft_404"}
            if text_has_any_hints(body, BOT_BLOCK_HINTS):
                return {"usable": "false", "class": "soft_fail", "status": str(status), "final_url": final_url, "reason": "bot_block"}
            if text_has_any_hints(body, PAYWALL_HINTS):
                return {"usable": "false", "class": "soft_fail", "status": str(status), "final_url": final_url, "reason": "paywall_hint"}

            if block_stale_articles:
                today_d = parse_today_date(today_iso)
                if today_d and looks_like_article_page(body):
                    pub = extract_published_dt(body)
                    if pub:
                        today_dt = datetime(today_d.year, today_d.month, today_d.day, tzinfo=timezone.utc)
                        age_days = (today_dt - pub).days
                        if age_days > int(max_article_age_days):
                            return {
                                "usable": "false",
                                "class": "soft_fail",
                                "status": str(status),
                                "final_url": final_url,
                                "reason": f"stale_article_age_days:{age_days}",
                            }

        if ("application/json" in ctype) or ("application/pdf" in ctype) or is_htmlish:
            return {"usable": "true", "class": "ok", "status": str(status), "final_url": final_url, "reason": "ok"}

        return {"usable": "false", "class": "soft_fail", "status": str(status), "final_url": final_url, "reason": f"bad_ctype:{ctype}"}
    except requests.exceptions.Timeout:
        return {"usable": "false", "class": "soft_fail", "status": "ERR_timeout", "final_url": url, "reason": "timeout"}
    except Exception:
        return {"usable": "false", "class": "soft_fail", "status": "ERR_exception", "final_url": url, "reason": "exception"}
    finally:
        try:
            if response is not None:
                response.close()
        except Exception:
            pass


def verify_urls_usable(
    urls: List[str],
    timeout_s: int,
    ua: str,
    today_iso: str,
    block_stale_articles: bool,
    max_article_age_days: int,
) -> Dict[str, Dict[str, str]]:
    return {
        url: check_url_usable_cached(url, int(timeout_s), ua, today_iso, bool(block_stale_articles), int(max_article_age_days))
        for url in urls
    }


def needs_replacement(meta: Dict[str, str]) -> bool:
    return (meta or {}).get("class") != "ok"


def apply_allowlist_policy(urls: List[str], report: Dict[str, Dict[str, str]], allowlist_norm: set[str]) -> None:
    for url in urls:
        if not url or url == METACULUS_FAQ_URL:
            continue
        if normalize_url_for_dedupe(url) in allowlist_norm:
            continue
        if host_is_always_allowed(url):
            continue
        meta = dict(report.get(url, {"usable": "false", "class": "soft_fail", "status": "", "final_url": url, "reason": "unknown"}))
        meta["usable"] = "false"
        meta["class"] = "soft_fail"
        meta["reason"] = "blocked_not_allowlisted"
        report[url] = meta
