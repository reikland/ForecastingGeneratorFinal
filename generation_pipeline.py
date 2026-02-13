from __future__ import annotations

from typing import Any, Dict, List

from openrouter_client import MODEL_DRAFT, MODEL_ONLINE, ORConfig, openrouter_chat, run_or
from prompts import (
    NO_MARKDOWN_RULE,
    RESEARCH_SYSTEM,
    assign_target_types,
    build_editor_prompt,
    build_repair_prompt,
    build_url_constraint_message,
    parse_repair_candidates,
)
from source_workflows import choose_vetted_replacements, gather_vetted_sources, rewrite_fine_print_remove_duplicates
from text_utils import (
    METACULUS_FAQ_URL,
    extract_urls_from_rc_fp,
    find_overlap_urls,
    normalize_url_for_dedupe,
    reassemble_sections,
    replace_urls_in_text,
    sanitize_plain_text,
    split_sections,
)
from url_qa import apply_allowlist_policy, needs_replacement, verify_urls_usable


def generate_for_topics(
    api_key: str,
    topics: List[str],
    today_iso: str,
    resolve_time: str,
    ui_cfg: Dict[str, Any],
    referer: str = "http://localhost:8501",
    title: str = "Topic2ForecastQ Streamlit",
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    targets = assign_target_types(len(topics))
    run_state = {"online_calls_used_total": 0}

    for i, topic in enumerate(topics):
        clean_topic = topic.strip()
        if not clean_topic:
            continue

        worst_case = int(ui_cfg["max_research_rounds"]) + (int(ui_cfg["max_repair_rounds"]) if ui_cfg["enable_repair"] else 0)
        if run_state["online_calls_used_total"] + worst_case > int(ui_cfg["hard_online_cap"]):
            raise RuntimeError("Safety cap would be exceeded for this topic (worst-case research+repair).")

        vetted_lines, vetted_urls, research_raw = gather_vetted_sources(
            api_key=api_key,
            topic=clean_topic,
            today_iso=today_iso,
            block_stale_articles=bool(ui_cfg["block_stale_articles"]),
            max_article_age_days=int(ui_cfg["max_article_age_days"]),
            url_timeout_s=int(ui_cfg["url_timeout_s"]),
            user_agent=str(ui_cfg["user_agent"]),
            target_vetted=int(ui_cfg["target_vetted"]),
            max_rounds=int(ui_cfg["max_research_rounds"]),
            k_per_round=int(ui_cfg["k_per_round"]),
            run_state=run_state,
            hard_online_cap=int(ui_cfg["hard_online_cap"]),
            temp=float(ui_cfg["temp"]),
            referer=referer,
            title=title,
        )

        allowlist_norm: set[str] = {normalize_url_for_dedupe(METACULUS_FAQ_URL)}
        allowlist_norm |= {normalize_url_for_dedupe(url) for url in vetted_urls}

        cfg_draft = ORConfig(
            api_key=api_key,
            model=MODEL_DRAFT,
            temperature=max(0.0, min(1.0, float(ui_cfg["temp"]))),
            max_tokens=int(max(600, int(ui_cfg["max_tokens"]))),
            timeout_s=120,
            retries=2,
            backoff_s=1.2,
            referer=referer,
            title=title,
        )

        draft = sanitize_plain_text(
            openrouter_chat(
                cfg_draft,
                [
                    {"role": "system", "content": NO_MARKDOWN_RULE},
                    {"role": "user", "content": f"Suggested type for this topic (soft): {targets[i] if i < len(targets) else 'binary'}"},
                    {
                        "role": "user",
                        "content": build_url_constraint_message(vetted_urls, int(ui_cfg["max_vetted_urls_in_prompt"]), METACULUS_FAQ_URL),
                    },
                    {"role": "user", "content": build_editor_prompt(today_iso, resolve_time, clean_topic)},
                ],
            )
        )
        draft = reassemble_sections(split_sections(draft))

        if ui_cfg["enable_dedupe_fp"]:
            sections = split_sections(draft)
            overlap = find_overlap_urls(sections.get("resolution", ""), sections.get("fine_print", ""))
            if overlap:
                sections["fine_print"] = rewrite_fine_print_remove_duplicates(
                    api_key=api_key,
                    fine_print=sections.get("fine_print", ""),
                    urls_to_remove=list(overlap.keys()),
                    referer=referer,
                    title=title,
                )
                draft = reassemble_sections(sections)

        rc_fp_urls = extract_urls_from_rc_fp(draft)
        rc_fp_report = verify_urls_usable(
            rc_fp_urls,
            timeout_s=int(ui_cfg["url_timeout_s"]),
            ua=str(ui_cfg["user_agent"]),
            today_iso=today_iso,
            block_stale_articles=bool(ui_cfg["block_stale_articles"]),
            max_article_age_days=int(ui_cfg["max_article_age_days"]),
        ) if rc_fp_urls else {}

        if ui_cfg["enforce_allowlist"] and rc_fp_urls:
            apply_allowlist_policy(rc_fp_urls, rc_fp_report, allowlist_norm)

        bad_urls = [url for url in rc_fp_urls if needs_replacement(rc_fp_report.get(url, {}))]
        repair_used = False
        repair_rounds_used = 0
        repair_mapping: Dict[str, str] = {}
        repair_raw_all = ""

        if ui_cfg["enable_repair"]:
            cfg_rep = ORConfig(
                api_key=api_key,
                model=MODEL_ONLINE,
                temperature=max(0.0, min(1.0, float(ui_cfg["temp"]))),
                max_tokens=900,
                timeout_s=120,
                retries=2,
                backoff_s=1.2,
                referer=referer,
                title=title,
            )

            while bad_urls and repair_rounds_used < int(ui_cfg["max_repair_rounds"]):
                if run_state["online_calls_used_total"] + 1 > int(ui_cfg["hard_online_cap"]):
                    break

                batch = bad_urls[: min(int(ui_cfg["repair_limit"]), len(bad_urls), 10)]
                ok_urls = [url for url in rc_fp_urls if url not in bad_urls]
                out_round = run_or(cfg_rep, RESEARCH_SYSTEM, build_repair_prompt(clean_topic, draft, batch, ok_urls))
                run_state["online_calls_used_total"] += 1
                repair_rounds_used += 1
                repair_raw_all += ("\n\n" + out_round.strip()) if out_round else ""

                cands = parse_repair_candidates(out_round)
                disallow = set(rc_fp_urls) | set(ok_urls) | set(batch) | set(repair_mapping.values())
                mapping = choose_vetted_replacements(
                    cands,
                    int(ui_cfg["url_timeout_s"]),
                    str(ui_cfg["user_agent"]),
                    today_iso,
                    bool(ui_cfg["block_stale_articles"]),
                    int(ui_cfg["max_article_age_days"]),
                    disallow,
                )

                if mapping:
                    repair_used = True
                    repair_mapping.update(mapping)
                    allowlist_norm |= {normalize_url_for_dedupe(v) for v in mapping.values()}
                    draft = reassemble_sections(split_sections(replace_urls_in_text(draft, mapping)))

                rc_fp_urls = extract_urls_from_rc_fp(draft)
                rc_fp_report = verify_urls_usable(
                    rc_fp_urls,
                    timeout_s=int(ui_cfg["url_timeout_s"]),
                    ua=str(ui_cfg["user_agent"]),
                    today_iso=today_iso,
                    block_stale_articles=bool(ui_cfg["block_stale_articles"]),
                    max_article_age_days=int(ui_cfg["max_article_age_days"]),
                ) if rc_fp_urls else {}

                if ui_cfg["enforce_allowlist"] and rc_fp_urls:
                    apply_allowlist_policy(rc_fp_urls, rc_fp_report, allowlist_norm)
                bad_urls = [url for url in rc_fp_urls if needs_replacement(rc_fp_report.get(url, {}))]

        if ui_cfg["enable_dedupe_fp"]:
            sections = split_sections(draft)
            overlap = find_overlap_urls(sections.get("resolution", ""), sections.get("fine_print", ""))
            if overlap:
                sections["fine_print"] = rewrite_fine_print_remove_duplicates(
                    api_key=api_key,
                    fine_print=sections.get("fine_print", ""),
                    urls_to_remove=list(overlap.keys()),
                    referer=referer,
                    title=title,
                )
                draft = reassemble_sections(sections)

        results.append(
            {
                "topic_index": i + 1,
                "topic": clean_topic,
                "target_type": targets[i] if i < len(targets) else "binary",
                "online_calls_used_total": run_state["online_calls_used_total"],
                "vetted_url_count": len(vetted_urls),
                "vetted_urls": vetted_urls,
                "vetted_lines": vetted_lines,
                "research_raw": research_raw,
                "draft_output": draft,
                "rc_fp_url_report": rc_fp_report,
                "rc_fp_bad_remaining": bad_urls,
                "repair_used": repair_used,
                "repair_rounds_used": repair_rounds_used,
                "repair_mapping": repair_mapping,
                "repair_raw": repair_raw_all,
            }
        )

    return results
