import json
import services.sources_mcp.server as srv
from pipeline.collect import run
from pipeline.seen import LocalSeen
from pipeline.storage import LocalStorage
from pipeline.triage import TriageBatch, Triaged


class FakeLLM:
    """Stands in for the model: marks government items as relevant."""

    def __init__(self):
        self.calls = 0

    def structured(self, system, user, schema, tier):
        self.calls += 1
        items = json.loads(user)
        out = [Triaged(id=i["id"], section="modernization_gov" if i["source"] == "Gov" else "skip",
                       player="government" if i["source"] == "Gov" else "none",
                       score=8 if i["source"] == "Gov" else 1, summary=i["title"]) for i in items]
        return TriageBatch(items=out), {"input": 100, "output": 20}


async def test_collect_dedups_and_triages(tmp_path, monkeypatch):
    async def hn(c, limit):
        return [{"source": "hackernews", "id": "1", "title": "Same story", "url": "https://x.com/a"}]

    async def rss(c, url, name, limit):
        if "cisa" in url:
            return [{"source": "Gov", "id": "g", "title": "CISA advisory", "url": "https://cisa.gov/a"}]
        if "fedscoop" in url:
            raise RuntimeError("feed down")
        return [{"source": name, "id": name, "title": "Same story", "url": "https://www.x.com/a/"}]

    monkeypatch.setattr(srv, "_hn_top", hn)
    monkeypatch.setattr(srv, "_rss_fetch", rss)
    monkeypatch.setattr(srv, "cache", srv.make_cache())

    storage = LocalStorage(tmp_path / "data")
    seen = LocalSeen(tmp_path / "seen.json")
    llm = FakeLLM()
    stats = await run("2026-12-14", storage=storage, seen=seen, server=srv.mcp, llm=llm)

    # 1 HN + 7 tech feeds + CISA collected; FedScoop failure did not stop the run
    assert stats["collected"] == 9
    # the same URL from HN and the tech feeds counts once
    assert stats["new"] == 2 and stats["kept"] == 1
    rows = [json.loads(l) for l in storage.read_text("raw/2026-12-14/triage.jsonl").splitlines()]
    assert {r["section"] for r in rows} == {"modernization_gov", "skip"}
    assert storage.read_text("raw/2026-12-14/gov.jsonl")

    # next day: nothing new, so no model call
    llm.calls = 0
    srv.cache = srv.make_cache()
    stats2 = await run("2026-12-15", storage=storage, seen=LocalSeen(tmp_path / "seen.json"),
                       server=srv.mcp, llm=llm)
    assert stats2["new"] == 0 and llm.calls == 0

    # a second run on the same day keeps the first run's triage
    srv.cache = srv.make_cache()
    await run("2026-12-14", storage=storage, seen=LocalSeen(tmp_path / "seen.json"),
              server=srv.mcp, llm=llm)
    assert len(storage.read_text("raw/2026-12-14/triage.jsonl").splitlines()) == 2


async def test_ignore_seen_retriages(tmp_path, monkeypatch):
    async def hn(c, limit):
        return [{"source": "hackernews", "id": "1", "title": "A", "url": "https://x.com/a"}]

    async def rss(c, url, name, limit):
        return []

    monkeypatch.setattr(srv, "_hn_top", hn)
    monkeypatch.setattr(srv, "_rss_fetch", rss)
    monkeypatch.setattr(srv, "cache", srv.make_cache())
    seen = LocalSeen(tmp_path / "seen.json")
    seen.mark([{"url": "https://x.com/a"}])
    monkeypatch.setenv("COLLECT_IGNORE_SEEN", "1")
    stats = await run("2026-12-14", storage=LocalStorage(tmp_path / "d"), seen=seen,
                      server=srv.mcp, llm=FakeLLM())
    assert stats["new"] == 1
