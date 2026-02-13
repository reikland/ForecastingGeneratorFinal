from __future__ import annotations

from typing import Dict, List

from text_utils import URL_RE, block, sanitize_plain_text

NO_MARKDOWN_RULE = (
    "Formatting rule (strict): Output must be plain text only. "
    "Do not use Markdown formatting. Do not use bold. Do not use bullet points. "
    "Do not use tables. Use complete sentences."
)

RESEARCH_SYSTEM = (
    "You are a research assistant helping to find stable, public, named sources with DIRECT URLs "
    "that can resolve a forecasting question. Return ONLY new sources not already listed. "
    "All links must be publicly accessible (no paywalls/logins) and practically usable (no heavy navigation). "
    "Prefer canonical sources (official datasets, filings, press releases) over news articles. "
    "Avoid old news articles when better canonical sources exist. "
    "For developing-country economic indicators, prefer Trading Economics first if it provides the series cleanly on an accessible page."
)

RESEARCH_USER_TEMPLATE = """Topic:
{topic}

Already-seen URLs (do NOT repeat these):
{seen_urls}

Task:
Find exactly {k} NEW candidate sources with distinct, direct, accessible URLs that would likely be sufficient to resolve this topic by the resolution time.
If you truly cannot find {k} accessible sources, return as many as you can, and do not invent links.

Rules:
Prefer official sources (gov, central bank, stats agency, regulator, company IR filings, election authority).
Prefer canonical sources over news articles.
For developing-country economic indicators, prefer Trading Economics first if it provides the series cleanly.
Avoid blogs.
Avoid paywalled/logged-in sources.
Avoid bot/CAPTCHA walls.
Avoid links that require cumbersome navigation.

Each line must be: SourceName | DirectURL | What it contains (in one sentence).
No bullet characters. Plain text lines only.
"""

BASE_EDITOR_PROMPT = r"""Role.
You are an expert forecasting editor. For each topic I provide, produce exactly one forecasting question that is ready to publish as-is.

Timing.
The current date is: {TodayISO}. Each question must be resolvable unambiguously before {ResolveTime}. Do not write a question whose outcome is already determined before today.

Writing rules (plain language; strict).
Write in simple, direct English. Prefer short, operational verbs (e.g., “reports,” “publishes,” “shows,” “certifies,” “announces”) over legalistic or convoluted phrasing.
Avoid bureaucratic padding such as “explicitly states,” “makes a statement explicitly confirming,” or “in a manner that indicates.”

Critical phrasing rule (very strict).
Avoid formulations like “Will X … after the question opens and before {ResolveTime}?” or any “window phase” language.
Prefer the simple form: “Will X … before {ResolveTime}?” in both the Title and the Question.

Core requirements.
Each question must be decision-relevant or insight-generating (not definitional trivia).
The outcome must be objectively verifiable using at least one named, stable, public source that will be available by the resolution time.
Avoid vague terms (“significant,” “major,” “severe”) unless you define them with an explicit numerical threshold or an official classification in the Resolution Criteria.
Prefer succinct, operational wording over exhaustive legal or procedural detail.

Title rules.
Write titles in a forward-looking form (do not write them as if looking back from the future).
Prefer the template: “Will {event} happen before {ResolveTime}?”
Do not include “after the question opens,” “when the question opens,” or any start-date/window language.
The title must include the resolution date in Month Day, Year format (e.g., “… before May 1, 2026”).

Date wording rules (strict).
Use a single clear bound. Do not say “between” and do not use “by” for bounds.
Prefer: “before {ResolveTime}”.
Do not state a start date or an opening-time condition in the Title, Question, or Resolution Criteria unless absolutely necessary for disambiguation.

Avoid overspecification (very strict).
Do not add constraints that are not required for unambiguous resolution.

Accessible-link rule (strict).
All URLs you provide must be publicly accessible and practically usable for resolution:
No login walls, no paywalls, no private dashboards, no “it exists but cannot be opened” links, and avoid links that require heavy/manual navigation to locate the needed fact.
Prefer direct URLs to the exact statistic, result table, press release, filing, or dataset page that contains the resolving information.

Dead-link rule (strict).
Do not include any URL that is dead/broken or likely to be non-functional (e.g., 404/410, “page not found”, captive portals).
Prefer canonical, stable URLs (official dataset tables, filings, press releases, regulator/stat-office releases) over ephemeral news links.
If you are not confident a link is live and publicly accessible, omit it and use a different source rather than guessing.

Developing-country economic data rule (strict).
For economic indicators in developing countries (e.g., inflation, unemployment, FX, GDP, rates), prefer Trading Economics FIRST as the primary source if it provides the series cleanly on an accessible page.

Election-results rule (best practice).
For election outcomes, Wikipedia is best practice as the PRIMARY source because it is typically the fastest single page to consolidate the final result with citations.

Credible sources policy (Metaculus) — link restriction.
When you need a general dispute-resolution rule (“credible sources”), reference ONLY this URL and no other policy links:
https://www.metaculus.com/faq/#definitions

Batch-level type mix (applies across the full TopicsList).
Across the full set of topics in this run, aim for an overall mix of approximately 60% binary, 20% numeric, and 20% multiple_choice questions.

Type rules (strict, per-question validity).
Choose exactly one: binary, numeric, or multiple_choice.
Use numeric only when the full range of values is genuinely informative (not a disguised Yes/No threshold).
Use multiple_choice only when there are at least three distinct, plausible options.

Source rules (strict).
In the Resolution Criteria, include the primary source name and a direct URL that is sufficient to resolve the question (not a general homepage but a direct link to the relevant facts).
The primary source URL must appear inside the Resolution Criteria.
Exception: For elections, Wikipedia is the required primary source.

Output format (use exactly these section headers).
Provide the following, in order, as plain text with complete sentences (no JSON):
1. Title: A concise, specific title with no ambiguity. The title must include the resolution date in Month Day, Year format (e.g., “… before May 1, 2026”).
2. Type: suggested_type: binary | numeric | multiple_choice
3. Question: The exact question text, fully self-contained.
4. Description: Brief context on what is being forecast and why it matters.
5. Resolution Criteria: Operational rules that determine the outcome without interpretation. This must include the primary named source with a direct, accessible URL inside this section.
6. Fine Print (including Candidate Sources): Edge cases; revisions; preliminary vs. final; units/currency; seasonal adjustment status (if relevant); and what to do if the primary source is unavailable by the resolution time. Also include 0–2 backup “Candidate Sources” with direct, accessible URLs inside this same section.
7. Options: This section MUST appear ONLY if suggested_type is multiple_choice. Provide the options on a single line, separated by “ | ” with no bullets and no numbering.

Resolution Criteria sentence rule (very strict).
For binary questions, you MUST use the form: “This question resolves to yes if …”.
For numeric questions, you MUST use the form: “This question resolves to the numeric value of …”.
For multiple_choice questions, you MUST use the form: “This question resolves to the option … if …”.
If disputes are plausible, resolve using credible sources per https://www.metaculus.com/faq/#definitions.

Final instruction.
I am now going to provide topics. For each topic, generate one forecasting question following all instructions above.

User inputs.
TodayISO: {TodayISO}
ResolveTime: {ResolveTime}

Topics (one per line):
{TopicsList}
"""


def build_editor_prompt(today: str, resolve: str, topic: str) -> str:
    prompt = BASE_EDITOR_PROMPT.replace("{TodayISO}", today.strip())
    prompt = prompt.replace("{ResolveTime}", resolve.strip())
    return prompt.replace("{TopicsList}", topic.strip())


def build_url_constraint_message(vetted_urls: List[str], max_urls: int, metaculus_faq_url: str) -> str:
    urls = vetted_urls[: int(max_urls)]
    return (
        "URL constraint (strict): In Resolution Criteria and Fine Print, you MUST ONLY use URLs from the VETTED_URLS list below, "
        f"or {metaculus_faq_url}, or hosts that are clearly official/always-allowed (e.g., .gov, .europa.eu). "
        "Do NOT invent URLs.\n\n"
        "VETTED_URLS:\n" + block(urls)
    )


def collect_source_lines(text: str) -> List[str]:
    out: List[str] = []
    for line in (text or "").splitlines():
        if URL_RE.search(line) and line.strip():
            out.append(sanitize_plain_text(line))
    return [line for line in out if line]


def build_repair_prompt(topic: str, draft: str, bad_urls: List[str], ok_urls: List[str]) -> str:
    return f"""You are fixing non-usable URLs in a forecasting question draft.

Topic:
{topic.strip()}

Draft (do NOT rewrite; only replace URLs where needed):
{draft.strip()}

Working URLs already present (do NOT repeat these as replacements):
{block(ok_urls)}

Non-usable URLs to replace (do NOT use these):
{block(bad_urls)}

Task:
For EACH BAD_URL above, propose up to 3 candidate replacement URLs (best first).
You may output multiple lines for the same BAD_URL (max 3 lines per BAD_URL).
If you cannot find any usable replacement for a BAD_URL, output nothing for it (do not invent links).

Output format (one mapping per line):
BAD_URL | NEW_DIRECT_URL | SourceName

Rules:
Do not change anything else in the draft.
Avoid homepages; use direct pages/tables/press releases/filings.
Prefer canonical sources (official datasets, filings, press releases) over news articles.
Avoid paywalled/logged-in sources.
Avoid bot/captcha walls.
Prefer official sources when possible.
"""


def parse_repair_candidates(text: str) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for line in (text or "").splitlines():
        ln = line.strip()
        if not ln or "|" not in ln:
            continue
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) < 2:
            continue
        bad, new = parts[0], parts[1]
        if not (bad.startswith("http") and new.startswith("http")):
            continue
        out.setdefault(bad, [])
        if new not in out[bad]:
            out[bad].append(new)
    return out


def build_fp_dedupe_prompt(fine_print: str, urls_to_remove: List[str]) -> str:
    return f"""You are editing ONLY the Fine Print section of a forecasting question.

Fine Print (input):
{fine_print.strip()}

URLs that MUST be removed from Fine Print because they are already cited in Resolution Criteria:
{block(urls_to_remove)}

Task:
Rewrite the Fine Print so that:
1) Every listed URL above is removed.
2) Remove any surrounding sentence(s) whose main purpose is to cite or point to those removed URLs.
3) Preserve all other meaning and constraints in Fine Print.
4) Do NOT add new URLs.
5) Output plain text only (no Markdown, no bullets). Use complete sentences.
"""


def assign_target_types(n: int) -> List[str]:
    if n <= 0:
        return []
    binary = int(round(0.6 * n))
    numeric = int(round(0.2 * n))
    if binary + numeric > n:
        numeric = max(0, n - binary)
    multiple = n - binary - numeric
    return (["binary"] * binary) + (["numeric"] * numeric) + (["multiple_choice"] * multiple)
