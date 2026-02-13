from __future__ import annotations

from typing import Dict, List, Tuple

from openrouter_client import MODEL_DEDUPE, MODEL_ONLINE, ORConfig, run_or
from prompts import (
    RESEARCH_SYSTEM,
    RESEARCH_USER_TEMPLATE,
    build_fp_dedupe_prompt,
    collect_source_lines,
)
from text_utils import dedupe, extract_urls, sanitize_plain_text
from url_qa import check_url_usable_cached


def gather_vetted_sources(
    api_key: str,
    topic: str,
    today_iso: str,
    block_stale_articles: bool,
    max_article_age_days: int,
    url_timeout_s: int,
    user_agent: str,
    target_vetted: int,
    max_rounds: int,
    k_per_round: int,
    run_state: Dict[str, int],
    hard_online_cap: int,
    temp: float,
    referer: str,
    title: str,
) -> Tuple[List[str], List[str], List[str]]:
    cfg = ORConfig(
        api_key=api_key,
        model=MODEL_ONLINE,
        temperature=max(0.0, min(1.0, temp)),
        max_tokens=900,
        timeout_s=120,
        retries=2,
        backoff_s=1.2,
        referer=referer,
        title=title,
    )

    seen_urls: List[str] = []
    vetted_lines: List[str] = []
    vetted_urls: List[str] = []
    raw_rounds: List[str] = []

    def add_if_ok(line: str) -> None:
        urls = extract_urls(line)
        if not urls:
            return
        url = urls[0]
        if url in vetted_urls:
            return
        meta = check_url_usable_cached(url, int(url_timeout_s), user_agent, today_iso, bool(block_stale_articles), int(max_article_age_days))
        if meta.get("class") == "ok":
            vetted_lines.append(line)
            vetted_urls.append(url)

    for _ in range(int(max_rounds)):
        if len(vetted_urls) >= int(target_vetted):
            break
        if run_state["online_calls_used_total"] + 1 > int(hard_online_cap):
            break

        user_msg = RESEARCH_USER_TEMPLATE.format(topic=topic.strip(), seen_urls="\n".join(seen_urls) or "(none)", k=int(min(10, max(1, k_per_round))))
        out = run_or(cfg, RESEARCH_SYSTEM, user_msg)
        run_state["online_calls_used_total"] += 1
        raw_rounds.append(out)

        for line in dedupe(collect_source_lines(out)):
            for url in extract_urls(line):
                if url not in seen_urls:
                    seen_urls.append(url)
            add_if_ok(line)

        for url in extract_urls(out):
            if url in vetted_urls:
                continue
            meta = check_url_usable_cached(url, int(url_timeout_s), user_agent, today_iso, bool(block_stale_articles), int(max_article_age_days))
            if meta.get("class") == "ok":
                vetted_urls.append(url)

        vetted_lines = dedupe(vetted_lines)
        vetted_urls = dedupe(vetted_urls)

    vetted_set = set(vetted_urls)
    cleaned_lines: List[str] = []
    for line in vetted_lines:
        urls = extract_urls(line)
        if urls and urls[0] in vetted_set:
            cleaned_lines.append(line)
    return dedupe(cleaned_lines), vetted_urls, raw_rounds


def choose_vetted_replacements(
    candidates_by_bad: Dict[str, List[str]],
    url_timeout_s: int,
    user_agent: str,
    today_iso: str,
    block_stale_articles: bool,
    max_article_age_days: int,
    disallow_urls: set[str],
) -> Dict[str, str]:
    chosen: Dict[str, str] = {}
    used_new: set[str] = set()

    for bad, candidates in (candidates_by_bad or {}).items():
        for new in (candidates or [])[:3]:
            if new in disallow_urls or new in used_new:
                continue
            meta = check_url_usable_cached(new, int(url_timeout_s), user_agent, today_iso, bool(block_stale_articles), int(max_article_age_days))
            if meta.get("class") == "ok":
                chosen[bad] = new
                used_new.add(new)
                break
    return chosen


def rewrite_fine_print_remove_duplicates(api_key: str, fine_print: str, urls_to_remove: List[str], referer: str, title: str) -> str:
    if not fine_print.strip() or not urls_to_remove:
        return fine_print

    cfg = ORConfig(
        api_key=api_key,
        model=MODEL_DEDUPE,
        temperature=0.0,
        max_tokens=900,
        timeout_s=120,
        retries=2,
        backoff_s=1.2,
        referer=referer,
        title=title,
    )
    system = "You are a precise editor. You only rewrite the provided text. You never add new facts or links."
    out = sanitize_plain_text(run_or(cfg, system, build_fp_dedupe_prompt(fine_print, urls_to_remove)))

    if set(extract_urls(out)) & set(urls_to_remove):
        out = "\n".join([ln for ln in out.splitlines() if not any(u in ln for u in urls_to_remove)]).strip()
    return out
