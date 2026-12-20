import datetime as dt
import json
from types import SimpleNamespace

import services.sources_mcp.server as srv
from pipeline import write
from pipeline.llm import ClaudeVertex, GeminiVertex
from pipeline.storage import LocalStorage
from pipeline.triage import TriageBatch, Triaged

FRIDAY = dt.date(2026, 12, 18)


class FakeWriter:
    def __init__(self):
        self.prompts = []

    def write(self, system, user, tier, web_search=False):
        self.prompts.append((system, user, web_search))
        if system.startswith(write.CHECK):
            return user, {"input": 10, "output": 10}
        name = user.split('"## ', 1)[1].split('"', 1)[0]
        body = "Learn zero trust." if name == "What to learn next" else "Outage hit [1]."
        return f"## {name}\n\n{body}", {"input": 100, "output": 50}


def seed(storage):
    rows = [
        {"title": "CISA advisory", "url": "https://cisa.gov/a", "section": "modernization_gov", "score": 9},
        {"title": "Junk", "url": "https://x.com/j", "section": "skip", "score": 0},
        {"title": "Old", "url": "https://x.com/o", "section": "dev_tools", "score": 7},
    ]
    storage.write_text("raw/2026-12-16/triage.jsonl", "".join(json.dumps(r) + "\n" for r in rows[:2]))
    storage.write_text("raw/2026-12-01/triage.jsonl", json.dumps(rows[2]) + "\n")  # outside the week


def test_gather_uses_this_week_and_drops_skips(tmp_path):
    s = LocalStorage(tmp_path)
    seed(s)
    items = write.gather(s, FRIDAY)
    assert [i["title"] for i in items] == ["CISA advisory"]


async def test_write_run_stores_issue_and_learning_log(tmp_path, monkeypatch):
    async def fake_article(c, url):
        return {"url": url, "title": "t", "text": "Full article body", "truncated": False}

    monkeypatch.setattr(srv, "_fetch_article", fake_article)
    monkeypatch.setattr(srv, "cache", srv.make_cache())
    raw, issues = LocalStorage(tmp_path / "raw"), LocalStorage(tmp_path / "issues")
    seed(raw)
    llm = FakeWriter()
    stats = await write.run(FRIDAY, raw=raw, issues=issues, server=srv.mcp, llm=llm)

    assert stats["items"] == 1 and stats["articles"] == 1
    assert "Full article body" in llm.prompts[0][0]  # sources live in the cached system prompt
    assert len(llm.prompts) == 18  # 9 sections, each written then checked
    md = issues.read_text("issues/2026-12-18/issue.md")
    assert md.startswith("# Tech News Factory: week of December 18, 2026")
    assert stats["missing_sections"] == []
    assert "([1](https://cisa.gov/a))" in md
    assert "<h2>The week in one page</h2>" in issues.read_text("issues/2026-12-18/issue.html")
    assert json.loads(issues.read_text("state/learning_log.json"))[0]["advice"] == "Learn zero trust."


def test_gemini_adapter_parses_structured_output():
    batch = TriageBatch(items=[Triaged(id="0", section="dev_tools", player="software", score=6, summary="s")])
    calls = {}

    def generate_content(model, contents, config):
        calls.update(model=model, schema=config.response_schema)
        return SimpleNamespace(parsed=batch, text=batch.model_dump_json(),
                               usage_metadata=SimpleNamespace(prompt_token_count=5, candidates_token_count=2))

    g = GeminiVertex(client=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    parsed, usage = g.structured("sys", "[]", TriageBatch, "fast")
    assert parsed.items[0].section == "dev_tools" and usage == {"input": 5, "output": 2}
    assert calls["model"] == "gemini-3.5-flash" and calls["schema"] is TriageBatch


def test_claude_adapter_uses_haiku_for_triage():
    seen = {}

    def parse(**kw):
        seen.update(kw)
        return SimpleNamespace(parsed_output=None, usage=SimpleNamespace(input_tokens=1, output_tokens=1))

    c = ClaudeVertex(client=SimpleNamespace(messages=SimpleNamespace(parse=parse)))
    c.structured("sys", "[]", TriageBatch, "fast")
    assert seen["model"] == "claude-haiku-5-5"


def test_link_citations_and_missing_sections():
    items = [{"url": "https://a.com"}, {"url": "https://b.com"}, {"url": "https://c.com"}]
    md = "Outage hit [1, 3]. Already linked [FedScoop](https://f.com). Bad ref [9]."
    out = write.link_citations(md, items)
    assert "([1](https://a.com), [3](https://c.com))" in out
    assert "[FedScoop](https://f.com)" in out and "[9]" in out
    assert write.missing_sections("## The week in one page\n## Try this week")[0] == "Industry temperature"


async def test_write_skips_stories_from_recent_issues_and_earlier_sections(tmp_path, monkeypatch):
    async def fake_article(c, url):
        return {"url": url, "title": "t", "text": "body", "truncated": False}

    monkeypatch.setattr(srv, "_fetch_article", fake_article)
    monkeypatch.setattr(srv, "cache", srv.make_cache())
    raw, issues = LocalStorage(tmp_path / "raw"), LocalStorage(tmp_path / "issues")
    rows = [
        {"title": "PyTorch release", "url": "https://pytorch.org/blog/x", "section": "dev_tools", "score": 9},
        {"title": "Zed adds agents", "url": "https://zed.dev/blog/agents", "section": "dev_tools", "score": 8},
    ]
    raw.write_text("raw/2026-12-17/triage.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    issues.write_text("issues/2026-12-11/issue.md",
                      "# Old\n\n## The week in one page\n\n1. PyTorch shipped ([PyTorch](https://pytorch.org/blog/x/)).\n")
    issues.write_text("issues/2026-12-11/sources.json", json.dumps(rows[:1]))
    issues.write_text("issues/2026-10-01/issue.md", "too old [Ancient story here](https://old.example/a)")

    llm = FakeWriter()
    stats = await write.run(FRIDAY, raw=raw, issues=issues, server=srv.mcp, llm=llm)

    assert stats["items"] == 1 and stats["past_issues"] == ["2026-12-11"]
    system = llm.prompts[0][0]
    assert "Zed adds agents" in system and "https://pytorch.org/blog/x" not in system.split("Source items")[1]
    assert "Stories covered:\n- PyTorch release" in system and "Ancient story" not in system
    asks = [u for s, u, _ in llm.prompts if not s.startswith(write.CHECK)]
    assert "already written" not in asks[0] and "## Industry temperature" in asks[1].split("already written")[1]
    assert all("at most" in a for a in asks)
