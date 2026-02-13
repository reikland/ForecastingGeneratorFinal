from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from generation_pipeline import generate_for_topics
from text_utils import iso_today, to_month_day_year
from url_qa import DEFAULT_UA

st.set_page_config(page_title="Topic → Forecasting Question (vetted URLs first)", layout="wide")
st.title("Topic → Actionable Forecasting Question (OpenRouter, vetted URLs first)")

with st.sidebar:
    st.subheader("OpenRouter")
    api_key = st.text_input("OpenRouter API key", type="password", key="api_key")
    st.caption("Models fixed: gpt-5.2-chat (draft), gpt-5.2-chat:online (research/repair), gpt-5.2-chat (FP dedupe).")

    st.subheader("Timing")
    today_iso = st.text_input("TodayISO", value=iso_today(), key="today_iso")
    resolve_time = st.text_input("ResolveTime (ISO preferred)", value="2026-05-01", key="resolve_time")
    st.caption(f"ResolveTime display hint: {to_month_day_year(resolve_time)}")

    st.subheader("Draft settings")
    temp = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05, key="temp")
    max_tokens = st.slider("Max tokens (draft)", 600, 4000, 1600, 100, key="max_tokens")

    st.subheader("Vetted-source harvesting (per topic)")
    target_vetted = st.slider("Target vetted URLs before drafting", 5, 50, 20, 1, key="target_vetted")
    max_research_rounds = st.slider("Max research rounds (each is one :online call)", 1, 12, 6, 1, key="max_research_rounds")
    k_per_round = st.slider("Sources requested per research round (<=10)", 1, 10, 10, 1, key="k_per_round")
    max_vetted_urls_in_prompt = st.slider("Max vetted URLs injected into the draft prompt", 5, 60, 30, 1, key="max_vetted_urls_in_prompt")

    st.subheader("URL QA (RC + Fine Print only)")
    url_timeout_s = st.slider("URL check timeout (s)", 4, 25, 12, 1, key="url_timeout_s")
    user_agent = st.text_input("User-Agent", value=DEFAULT_UA, key="user_agent")
    block_stale_articles = st.checkbox("Block stale news/article URLs", value=True, key="block_stale_articles")
    max_article_age_days = st.slider("Max age for article pages (days)", 30, 3650, 365, 30, key="max_article_age_days")

    st.subheader("Policy")
    enforce_allowlist = st.checkbox("Enforce allowlist (blocks invented URLs)", value=True, key="enforce_allowlist")
    enable_repair = st.checkbox("Repair non-usable RC/Fine Print URLs", value=True, key="enable_repair")
    max_repair_rounds = st.slider("Repair rounds per topic", 0, 3, 2, 1, key="max_repair_rounds")
    repair_limit = st.slider("Max BAD_URLs handled per repair round", 1, 10, 6, 1, key="repair_limit")
    enable_dedupe_fp = st.checkbox("Deduplicate RC vs Fine Print URLs", value=True, key="enable_dedupe_fp")

    st.subheader("Safety cap")
    hard_online_cap = st.number_input("Hard cap on total :online calls per run", min_value=0, max_value=5000, value=300, step=10, key="hard_online_cap")

st.markdown("### Input topics")
topics_raw = st.text_area("One topic per line.", value="", height=160, key="topics_raw")
run = st.button("Generate", type="primary", use_container_width=True)


def render_results(res: List[Dict[str, Any]]) -> None:
    st.success("Done.")
    st.markdown("### Outputs")

    for item in res:
        st.markdown(f"#### Topic {item['topic_index']} (target type: {item['target_type']})")
        st.write(item["topic"])
        st.caption(f"Vetted URLs before drafting: {item['vetted_url_count']}  |  :online calls (run total): {item['online_calls_used_total']}")

        with st.expander("Vetted URL pool (for this topic)", expanded=False):
            st.code("\n".join(item.get("vetted_urls", [])[:200]), language="text")

        if item.get("research_raw"):
            with st.expander("Online research (raw rounds)", expanded=False):
                for i, raw in enumerate(item["research_raw"], start=1):
                    st.markdown(f"Round {i} output:")
                    st.code(raw or "", language="text")

        with st.expander("URL QA (Resolution Criteria + Fine Print)", expanded=True):
            rep = item.get("rc_fp_url_report", {})
            remaining = item.get("rc_fp_bad_remaining", [])
            st.write(f"URLs checked in RC/Fine Print: {len(rep)}")
            st.write(f"Non-usable URLs remaining: {len(remaining)}")

            if item.get("repair_used"):
                st.write(f"Repair USED (rounds: {item.get('repair_rounds_used', 0)})")
                if item.get("repair_mapping"):
                    st.code("\n".join([f"{k} -> {v}" for k, v in item["repair_mapping"].items()]), language="text")

            if rep:
                st.code(
                    "\n".join(
                        [
                            f"{u} | {rep[u].get('class','')} | {rep[u].get('status','')} | {rep[u].get('reason','')} | {rep[u].get('final_url','')}"
                            for u in rep.keys()
                        ]
                    ),
                    language="text",
                )

            if item.get("repair_raw"):
                with st.expander("Repair raw output", expanded=False):
                    st.code(item["repair_raw"], language="text")

        st.markdown("Generated question:")
        st.code(item["draft_output"], language="text")
        st.divider()

    chunks: List[str] = []
    for item in res:
        chunks.append(f"TOPIC {item['topic_index']}: {item['topic']}\n")
        chunks.append(f"VETTED_URL_COUNT: {item.get('vetted_url_count', 0)}\n")
        if item.get("vetted_urls"):
            chunks.append("VETTED_URLS:\n" + "\n".join(item["vetted_urls"]) + "\n")
        chunks.append("\nOUTPUT:\n" + item["draft_output"] + "\n\n")
        chunks.append("RC/FINE PRINT URL QA:\n")
        for url, meta in item.get("rc_fp_url_report", {}).items():
            chunks.append(f"{url} | {meta.get('class','')} | {meta.get('status','')} | {meta.get('reason','')} | {meta.get('final_url','')}\n")
        if item.get("repair_used"):
            chunks.append(f"\nREPAIR ROUNDS USED: {item.get('repair_rounds_used', 0)}\n")
            chunks.append("REPAIR MAPPING:\n")
            for k, v in (item.get("repair_mapping") or {}).items():
                chunks.append(f"{k} -> {v}\n")
        remaining = item.get("rc_fp_bad_remaining", [])
        if remaining:
            chunks.append("\nNON-USABLE REMAINING:\n" + "\n".join(remaining) + "\n")
        chunks.append("\n" + "=" * 80 + "\n\n")

    st.download_button(
        "Download all outputs (.txt)",
        data="".join(chunks).encode("utf-8"),
        file_name="forecast_questions.txt",
        mime="text/plain",
        use_container_width=True,
    )


if run:
    if not api_key.strip():
        st.error("Please provide an OpenRouter API key in the sidebar.")
        st.stop()

    topics = [ln.strip() for ln in (topics_raw or "").splitlines() if ln.strip()]
    if not topics:
        st.error("Please paste at least one topic (one per line).")
        st.stop()

    ui_cfg = {
        "temp": temp,
        "max_tokens": max_tokens,
        "target_vetted": target_vetted,
        "max_research_rounds": max_research_rounds,
        "k_per_round": k_per_round,
        "max_vetted_urls_in_prompt": max_vetted_urls_in_prompt,
        "url_timeout_s": url_timeout_s,
        "user_agent": user_agent or DEFAULT_UA,
        "block_stale_articles": block_stale_articles,
        "max_article_age_days": max_article_age_days,
        "enforce_allowlist": enforce_allowlist,
        "enable_repair": enable_repair,
        "max_repair_rounds": max_repair_rounds,
        "repair_limit": repair_limit,
        "enable_dedupe_fp": enable_dedupe_fp,
        "hard_online_cap": hard_online_cap,
    }

    worst_per_topic = int(max_research_rounds) + (int(max_repair_rounds) if enable_repair else 0)
    worst_total = worst_per_topic * len(topics)
    if worst_total > int(hard_online_cap):
        st.error(
            "Safety cap would be exceeded in worst-case.\n"
            f"Worst per topic (:online calls): {worst_per_topic}\n"
            f"Topics: {len(topics)}\n"
            f"Worst-case total: {worst_total}\n"
            f"Hard cap: {hard_online_cap}\n\n"
            "Fix: reduce max research rounds, reduce repair rounds, reduce topics, or increase the hard cap."
        )
        st.stop()

    with st.spinner("Generating..."):
        try:
            res = generate_for_topics(
                api_key=api_key.strip(),
                topics=topics,
                today_iso=today_iso.strip(),
                resolve_time=resolve_time.strip(),
                ui_cfg=ui_cfg,
            )
        except Exception as e:
            st.exception(e)
            st.stop()

    st.session_state["gen_results"] = res

res_last: List[Dict[str, Any]] = st.session_state.get("gen_results", [])
if res_last:
    render_results(res_last)
else:
    st.info("No results yet. Paste topics and click Generate.")
