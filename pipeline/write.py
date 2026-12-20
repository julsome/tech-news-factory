"""Friday write job: a week of triaged items -> one briefing issue.

Steps: gather -> research (read full articles) -> draft (Claude Sonnet) ->
check (second pass) -> store issues/{week}/issue.md, issue.html, sources.json.

Run:  GCP_PROJECT=... STORAGE_URL=gs://...-raw ISSUES_URL=gs://...-issues python -m pipeline.write
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
import re
from collections import defaultdict
from zoneinfo import ZoneInfo

from pipeline.seen import fingerprint
from pipeline.storage import make_storage

log = logging.getLogger("write")
ET = ZoneInfo("America/New_York")
MAX_ITEMS = 150          # cap on what the writer reads (the main cost lever)
MAX_ARTICLES = 25        # full articles fetched for the top stories
ARTICLE_CHARS = 6000
LOOKBACK_DAYS = 35       # earlier issues the writer must not repeat
PER_SECTION = {"market_moves": 40, "modernization_gov": 30, "industry_temperature": 20,
               "dev_tools": 20, "humans_in_loop": 12, "work_smarter": 12, "try_this_week": 16}

STYLE = """You write "Tech News Factory", a weekly briefing for one reader: a technology VP/CTO who
works on portfolio rationalization and modernization, especially secure data and government
systems, wants to spend less time at a desk, and is on a continuous learning journey.

Write in plain, direct English. Short paragraphs. No hype. Go deep: explain what happened, why it
happened, who wins and loses, and what this reader should do or watch. Every factual claim must
link to its source with a Markdown link taken from the source items; never invent a URL. Cite
inline as links whose text is a few words, e.g. ([FedScoop](https://...)). Do not use numbered
citations like [3]. No diagrams, ASCII art or code blocks. If the material for a section is thin,
say so briefly rather than padding.

Shorter is better. Word counts are ceilings, not targets: a two-paragraph section is fine when
the week was quiet. Never pad. Never repeat a story: each story appears in exactly one section
of this issue, and a story already covered in a recent issue is left out unless something
materially new happened, in which case say only what is new in a sentence or two."""

# (heading, word ceiling, what it covers). Roughly 4,500 words in all.
SECTION_PLAN = [
    ("Industry temperature", 450,
     "Hiring, layoffs, funding, sentiment; what people fear or are excited about."),
    ("Market moves by player", 1000,
     "Use ### subsections for Cloud providers, Model providers, Software vendors, Integrators and "
     "implementers, Hardware and infrastructure. Skip a subsection with nothing notable."),
    ("Modernization and secure government systems", 800,
     "Portfolio rationalization, legacy modernization, FedRAMP/CMMC/IL5, agency programs and awards."),
    ("Developer tools and automation", 700,
     "Always end with a short \"### Shifts in developer preference\" subsection (about 150 words) "
     "on one trend in what developers adopt or drop, such as the move from VS Code to AI-native "
     "editors (Cursor, Windsurf, Zed), JetBrains, or terminal coding agents; AI coding assistants; "
     "languages and frameworks; CI/CD and platform engineering. Use web search for current signals "
     "(developer surveys, GitHub stars and releases, pricing or licensing changes, Hacker News and "
     "Lobsters debates), pick a trend not covered in recent issues, and say what it means for an "
     "engineering organization's tool standards. Before that subsection, cover this week's "
     "developer tool and automation news from the source items."),
    ("Humans in the loop", 400, "Where review, approval and trust bottlenecks sit, and how teams handle them."),
    ("Work smarter, away from the desk", 300, "Tools and habits for getting more done with less desk time."),
    ("Try this week", 450,
     "Two or three hands-on links. For each: what it is, a 15-minute starter task, and the line "
     "\"Want to prototype this together? Reply in the project thread.\""),
    ("What to learn next", 350,
     "Direct advice: one skill, one read, one conversation to have, tied to this week's news and "
     "building on the learning log (avoid repeating recent recommendations)."),
]
SUMMARY = ("The week in one page", 300,
           "Five numbered items: the most important things that happened and why they matter to this "
           "reader. Base it on the sections below.")

CHECK = """You are the fact-checker for one section of a briefing. Compare every claim with the
source items. Fix any claim the sources do not support, remove any link that is not in the
source items, and keep everything else word for word. Return only the corrected section in
Markdown, starting with its heading."""


def week_days(friday: dt.date) -> list[str]:
    return [(friday - dt.timedelta(days=i)).isoformat() for i in range(7)]


LINK = re.compile(r"\]\((https?://[^)\s]+)\)")


def recent_issues(issues, friday: dt.date) -> list[dict]:
    """Issues from the last LOOKBACK_DAYS before this one, oldest first."""
    start = (friday - dt.timedelta(days=LOOKBACK_DAYS)).isoformat()
    out = []
    for key in issues.list("issues/"):
        parts = key.split("/")
        if len(parts) == 3 and parts[2] == "issue.md" and start <= parts[1] < friday.isoformat():
            sources = issues.read_text(f"issues/{parts[1]}/sources.json")
            out.append({"week": parts[1], "md": issues.read_text(key) or "",
                        "sources": json.loads(sources) if sources else []})
    return sorted(out, key=lambda p: p["week"])


def linked_urls(md: str) -> set[str]:
    return {fingerprint({"url": u}) for u in LINK.findall(md)}


def recap(past: list[dict], max_titles: int = 80) -> str:
    """What the reader has already seen: each recent issue's one-page summary and the
    titles of the stories it linked."""
    blocks = []
    for p in past:
        summary = p["md"].split("## The week in one page", 1)
        summary = summary[1].split("\n## ", 1)[0].strip()[:3000] if len(summary) == 2 else ""
        linked = linked_urls(p["md"])
        titles = [s.get("title") for s in p["sources"] if s.get("title") and fingerprint(s) in linked]
        anchors = [t for t, _ in re.findall(r"\[([^\]]{12,})\]\((https?://[^)\s]+)\)", p["md"])]
        stories = list(dict.fromkeys(titles + anchors))[:max_titles]
        blocks.append(f"Issue of {p['week']}:\n{summary}\nStories covered:\n"
                      + "\n".join(f"- {t}" for t in stories))
    return "\n\n".join(blocks)


def gather(storage, friday: dt.date, exclude: set[str] = frozenset()) -> list[dict]:
    rows = []
    for day in week_days(friday):
        text = storage.read_text(f"raw/{day}/triage.jsonl")
        if text:
            rows += [json.loads(l) for l in text.splitlines() if l.strip()]
    by_section = defaultdict(list)
    seen_urls = set()
    for r in rows:
        if r.get("url") in seen_urls or fingerprint(r) in exclude:
            continue
        seen_urls.add(r.get("url"))
        if r.get("section") not in (None, "skip"):
            by_section[r["section"]].append(r)
    picked = []
    for section, items in by_section.items():
        items.sort(key=lambda r: (r.get("score", 0), r.get("comments") or 0), reverse=True)
        picked += items[:PER_SECTION.get(section, 10)]
    picked.sort(key=lambda r: r.get("score", 0), reverse=True)
    return picked[:MAX_ITEMS]


async def research(items: list[dict], server=None) -> dict[str, str]:
    """Fetch full text for the top stories through sources-mcp (cached)."""
    from mcp.client.client import Client

    if server is None:
        url = os.environ.get("SOURCES_MCP_URL")
        if url:
            server = url
        else:
            from services.sources_mcp.server import mcp as server
    texts: dict[str, str] = {}
    targets = [i["url"] for i in items if i.get("url", "").startswith("http")][:MAX_ARTICLES]
    async with Client(server) as c:
        for url in targets:
            try:
                r = await c.call_tool("fetch_article", {"url": url})
                data = r.structured_content or json.loads(r.content[0].text)
                texts[url] = (data.get("text") or "")[:ARTICLE_CHARS]
            except Exception as e:
                log.warning("fetch failed %s: %s", url, e)
    return texts


def source_block(items: list[dict], texts: dict[str, str]) -> str:
    lines = []
    for n, i in enumerate(items, 1):
        lines.append(json.dumps({
            "n": n, "section": i.get("section"), "player": i.get("player"), "score": i.get("score"),
            "title": i.get("title"), "url": i.get("url"), "source": i.get("source"),
            "summary": i.get("summary"), "full_text": texts.get(i.get("url", ""), ""),
        }, ensure_ascii=False))
    return "\n".join(lines)


def draft_and_check(items, texts, learning_log, friday, llm=None, past_recap=""):
    """Write one section per call so each gets room for depth. The sources sit in the
    system prompt, so repeat calls reuse the cached prefix."""
    if llm is None:
        from pipeline.llm import make_llm
        llm = make_llm()
    sources = source_block(items, texts)
    already = (f"\n\nAlready covered in recent issues (do not repeat these stories unless "
               f"something materially new happened):\n{past_recap}" if past_recap else "")
    context = (f"\n\nWeek ending {friday.isoformat()}.{already}\n\nLearning log (most recent last):\n"
               f"{json.dumps(learning_log[-12:], ensure_ascii=False)}\n\nSource items, one JSON per line:\n"
               f"{sources}")
    writer_system, check_system = STYLE + context, CHECK + context
    web = os.environ.get("WRITER_WEB_SEARCH", "1") == "1"
    check = os.environ.get("WRITER_CHECK", "1") == "1"
    usage = []

    def section(name, words, guide, extra=""):
        ask = (f"Write only the section \"## {name}\", at most {words} words; shorter is better. "
               f"{guide} Start with the line \"## {name}\".{extra}")
        text, u = llm.write(writer_system, ask, "smart", web_search=web and name != SUMMARY[0])
        usage.append(u)
        if check:
            text, u = llm.write(check_system, text, "smart")
            usage.append(u)
        if f"## {name}" not in text:
            text = f"## {name}\n\n{text}"
        return text.strip()

    body = []
    for spec in SECTION_PLAN:
        earlier = ("\n\nSections already written for this issue. Do not cover any story, "
                   "product or link they already cover; pick different material or write less:"
                   "\n\n" + "\n\n".join(body)) if body else ""
        body.append(section(*spec, extra=earlier))
    summary = section(*SUMMARY, extra="\n\nThe other sections:\n\n" + "\n\n".join(body))
    title = f"# Tech News Factory: week of {friday.strftime('%B %-d, %Y')}"
    return "\n\n".join([title, summary, *body]) + "\n", usage


SECTIONS = [SUMMARY[0]] + [name for name, _, _ in SECTION_PLAN]


def link_citations(md: str, items: list[dict]) -> str:
    """Turn leftover numbered citations like [3] or [3, 16] into links to source n."""
    def repl(m):
        links = []
        for n in re.split(r",\s*", m.group(1)):
            i = int(n)
            if 1 <= i <= len(items) and items[i - 1].get("url"):
                links.append(f"[{i}]({items[i - 1]['url']})")
        return "(" + ", ".join(links) + ")" if links else m.group(0)
    return re.sub(r"(?<![\]!(])\[(\d+(?:,\s*\d+)*)\](?![(:])", repl, md)


def missing_sections(md: str) -> list[str]:
    return [s for s in SECTIONS if f"## {s}" not in md]


def to_html(md: str) -> str:
    import markdown

    body = markdown.markdown(md, extensions=["extra", "sane_lists"])
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Tech News Factory</title>"
            "<style>body{font:17px/1.6 Georgia,serif;max-width:720px;margin:2em auto;padding:0 1em;color:#222}"
            "h1,h2,h3{font-family:Helvetica,Arial,sans-serif}h2{border-top:1px solid #ddd;padding-top:1em}"
            "a{color:#0b57d0}</style></head><body>" + body + "</body></html>")


def extract_learning(md: str) -> str:
    part = md.split("## What to learn next", 1)
    return part[1].split("\n## ", 1)[0].strip()[:1500] if len(part) == 2 else ""


async def run(friday: dt.date | None = None, raw=None, issues=None, server=None, llm=None) -> dict:
    friday = friday or dt.datetime.now(ET).date()
    raw = raw or make_storage()
    issues = issues or make_storage(os.environ.get("ISSUES_URL"))
    past = recent_issues(issues, friday)
    covered = set().union(*(linked_urls(p["md"]) for p in past)) if past else set()
    items = gather(raw, friday, exclude=covered)
    if not items:
        raise RuntimeError(f"no triaged items for week ending {friday}")
    texts = await research(items, server)
    log_text = issues.read_text("state/learning_log.json")
    learning_log = json.loads(log_text) if log_text else []

    md, usage = draft_and_check(items, texts, learning_log, friday, llm=llm, past_recap=recap(past))
    md = link_citations(md, items)
    missing = missing_sections(md)
    if missing:
        log.warning("issue is missing sections: %s", missing)
    week = friday.isoformat()
    issues.write_text(f"issues/{week}/issue.md", md)
    issues.write_text(f"issues/{week}/issue.html", to_html(md))
    issues.write_text(f"issues/{week}/sources.json", json.dumps(items, ensure_ascii=False))
    learning_log.append({"week": week, "advice": extract_learning(md)})
    issues.write_text("state/learning_log.json", json.dumps(learning_log, ensure_ascii=False))
    stats = {"week": week, "items": len(items), "articles": len(texts),
             "past_issues": [p["week"] for p in past], "excluded_urls": len(covered),
             "words": len(md.split()), "missing_sections": missing, "usage": usage}
    issues.write_text(f"issues/{week}/run.json", json.dumps(stats))
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(asyncio.run(run()), indent=2, default=str))
