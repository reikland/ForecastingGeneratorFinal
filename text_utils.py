from __future__ import annotations

import re
from datetime import date
from typing import Dict, List, Tuple
from urllib.parse import urlparse, urlunparse

URL_RE = re.compile(r"https?://[^\s)>\"]+")

METACULUS_FAQ_URL = "https://www.metaculus.com/faq/#definitions"

ALWAYS_ALLOWED_HOST_SUFFIXES = (
    ".gov",
    ".gov.uk",
    ".gouv.fr",
    ".europa.eu",
    "wikipedia.org",
    "tradingeconomics.com",
    "sec.gov",
    "ecb.europa.eu",
    "imf.org",
    "worldbank.org",
    "oecd.org",
    "un.org",
    "stlouisfed.org",
)

_SECTION_PATTERNS: List[Tuple[str, str]] = [
    ("title", r"(?im)^\s*(?:\d+\.\s*)?Title:\s*"),
    ("type", r"(?im)^\s*(?:\d+\.\s*)?Type:\s*"),
    ("question", r"(?im)^\s*(?:\d+\.\s*)?Question:\s*"),
    ("description", r"(?im)^\s*(?:\d+\.\s*)?Description:\s*"),
    ("resolution", r"(?im)^\s*(?:\d+\.\s*)?Resolution\s+Criteria:\s*"),
    ("fine_print", r"(?im)^\s*(?:\d+\.\s*)?Fine\s+Print(?:\s*\(including\s+Candidate\s+Sources\))?:\s*"),
    ("options", r"(?im)^\s*(?:\d+\.\s*)?Options:\s*"),
]


def iso_today() -> str:
    return date.today().isoformat()


def to_month_day_year(iso_dt: str) -> str:
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", (iso_dt or "").strip())
    if not m:
        return iso_dt
    y, mm, dd = int(m.group(1)), int(m.group(2)), int(m.group(3))
    months = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ]
    return f"{months[mm - 1]} {dd}, {y}"


def sanitize_plain_text(text: str) -> str:
    if not text:
        return ""
    t = text.replace("**", "").replace("__", "")
    t = re.sub(r"^\s*[•\-\*]\s+", "", t, flags=re.MULTILINE)
    t = re.sub(r"^\s*#+\s*", "", t, flags=re.MULTILINE)
    return t.strip()


def extract_urls(text: str) -> List[str]:
    urls = URL_RE.findall(text or "")
    cleaned = [u.rstrip(".,;:!?'\"\\])}>") for u in urls]
    out: List[str] = []
    seen = set()
    for url in cleaned:
        if url and url not in seen:
            seen.add(url)
            out.append(url)
    return out


def normalize_url_for_dedupe(url: str) -> str:
    if not url:
        return ""
    try:
        p = urlparse(url.strip())
        scheme = (p.scheme or "").lower()
        netloc = (p.netloc or "").lower()
        path = (p.path or "").rstrip("/")
        return urlunparse((scheme, netloc, path, "", "", ""))
    except Exception:
        return url.strip().rstrip("/")


def split_sections(text: str) -> Dict[str, str]:
    out = {k: "" for k in ["title", "type", "question", "description", "resolution", "fine_print", "options"]}
    content = (text or "").strip().replace("\r\n", "\n").replace("\r", "\n")
    if not content:
        return out

    hits: List[Tuple[int, int, str]] = []
    for key, pattern in _SECTION_PATTERNS:
        match = re.search(pattern, content)
        if match:
            hits.append((match.start(), match.end(), key))

    if not hits:
        return out

    hits.sort(key=lambda x: x[0])
    for i, (_, end, key) in enumerate(hits):
        nxt = hits[i + 1][0] if i + 1 < len(hits) else len(content)
        out[key] = content[end:nxt].strip()
    return out


def reassemble_sections(sec: Dict[str, str]) -> str:
    parts = [
        "1. Title: " + (sec.get("title", "").strip()),
        "2. Type: " + (sec.get("type", "").strip()),
        "3. Question: " + (sec.get("question", "").strip()),
        "4. Description: " + (sec.get("description", "").strip()),
        "5. Resolution Criteria: " + (sec.get("resolution", "").strip()),
        "6. Fine Print (including Candidate Sources): " + (sec.get("fine_print", "").strip()),
    ]
    options = (sec.get("options", "") or "").strip()
    if options:
        parts.append("7. Options: " + options)
    return "\n\n".join(parts).strip()


def extract_urls_from_rc_fp(draft: str) -> List[str]:
    sec = split_sections(draft)
    return extract_urls((sec.get("resolution", "") + "\n" + sec.get("fine_print", "")).strip())


def replace_urls_in_text(text: str, replacements: Dict[str, str]) -> str:
    if not text or not replacements:
        return text or ""
    out = text
    for bad in sorted(replacements, key=len, reverse=True):
        out = out.replace(bad, replacements[bad])
    return out


def find_overlap_urls(rc_text: str, fp_text: str) -> Dict[str, str]:
    rc_urls = extract_urls(rc_text)
    fp_urls = extract_urls(fp_text)
    rc_norm_to_raw = {normalize_url_for_dedupe(u): u for u in rc_urls}
    overlap: Dict[str, str] = {}
    for fp_url in fp_urls:
        norm = normalize_url_for_dedupe(fp_url)
        if norm in rc_norm_to_raw:
            overlap[fp_url] = rc_norm_to_raw[norm]
    return overlap


def host_is_always_allowed(url: str) -> bool:
    try:
        netloc = (urlparse(url).netloc or "").lower()
        netloc = netloc[4:] if netloc.startswith("www.") else netloc
        return any(netloc == sfx or netloc.endswith(sfx) for sfx in ALWAYS_ALLOWED_HOST_SUFFIXES)
    except Exception:
        return False


def block(lines: List[str]) -> str:
    return "\n".join(lines) if lines else "(none)"


def dedupe(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
