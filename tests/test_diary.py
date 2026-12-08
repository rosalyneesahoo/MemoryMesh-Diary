from diary.engine import Diary


def make(*replies):
    queue = list(replies)
    return Diary(":memory:", generate=lambda p, as_json=False: queue.pop(0), use_models=False)


def reply(value, relation="new", attribute="city", **extra):
    return {"facts": [{"subject": "Me", "attribute": attribute, "value": value, "relation": relation, **extra}]}


def test_decisions_and_history():
    d = make(reply("Mysuru"), reply("Bengaluru", "changes"), reply("Bengaluru"), reply("Delhi", "changes"),
             reply("Pune", "conflicts"), reply("Goa", certainty="unsure"))
    assert d.add("a", "2026-01-01")["facts"][0]["action"] == "ADD_NEW"
    second = d.add("b", "2026-02-01")
    assert second["facts"][0]["action"] == "REPLACE"
    assert d.add("c", "2026-03-01")["facts"][0]["action"] == "LINK_SUPPORT"
    assert d.add("d", "2026-04-01", "unknown_user")["facts"][0]["action"] == "REJECT"
    assert d.add("e", "2026-05-01")["facts"][0]["action"] == "FLAG_FOR_REVIEW"
    assert d.add("f", "2026-06-01")["facts"][0]["action"] == "FLAG_FOR_REVIEW"
    assert [f["value"] for f in d.memories() if f["status"] == "current"] == ["Bengaluru"]
    d.delete(second["id"])
    assert [f["value"] for f in d.memories() if f["status"] == "current"] == ["Mysuru"]


def test_entry_kept_when_ai_fails():
    from diary import llm

    def broken(prompt, as_json=False):
        raise llm.LLMError("offline")

    d = Diary(":memory:", generate=broken, use_models=False)
    e = d.add("hello")
    assert e["error"] == "offline" and e["text"] == "hello" and not e["analysed"]
