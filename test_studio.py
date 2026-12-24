import json

import pytest

from studio import (
    Agent,
    AgentConfig,
    BM25Index,
    build_index,
    chunk_text,
    evaluate,
    extractive_answer,
    read_document,
    tokenize,
)


def test_tokenize_lowercases_and_splits():
    assert tokenize("Refund in 30 Days!") == ["refund", "in", "30", "days"]


def test_chunk_text_overlaps_and_covers():
    text = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_text("a.md", text, size=200, overlap=50)
    assert len(chunks) > 3
    assert chunks[0].citation == "[a.md#0]"
    assert "word299" in chunks[-1].text


def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("a.md", "hello", size=100, overlap=100)


def test_read_csv_turns_rows_into_text(tmp_path):
    p = tmp_path / "pricing.csv"
    p.write_text("plan,price\nGrowth,49 dollars\n", encoding="utf-8")
    text = read_document(p)
    assert "plan: Growth" in text and "price: 49 dollars" in text


def test_read_json_list(tmp_path):
    p = tmp_path / "faq.json"
    p.write_text(json.dumps([{"q": "refund", "a": "30 days"}]), encoding="utf-8")
    assert "30 days" in read_document(p)


def test_read_document_rejects_unknown_type(tmp_path):
    p = tmp_path / "x.pdf"
    p.write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError):
        read_document(p)


def test_bm25_ranks_relevant_chunk_first():
    chunks = chunk_text("a.md", "Refunds are available within 30 days.", 800, 0)
    chunks += chunk_text("b.md", "Shipping is free over 50 dollars.", 800, 0)
    hits = BM25Index(chunks).search("how do refunds work")
    assert hits and hits[0][1].doc == "a.md"


def test_extractive_answer_cites_sources():
    chunks = chunk_text("handbook.md", "Refunds take five business days.", 800, 0)
    hits = BM25Index(chunks).search("refund days")
    answer = extractive_answer("refund days", hits)
    assert "five business days" in answer
    assert "[handbook.md#0]" in answer


def test_agent_ask_without_key_uses_extractive_mode():
    config = AgentConfig(docs=["examples/handbook.md", "examples/pricing.csv"])
    agent = Agent(config, build_index(config, "."), api_key="")
    out = agent.ask("How long do I have to request a refund?")
    assert "30 days" in out["answer"]
    assert out["sources"][0]["doc"] == "handbook.md"
    assert [s["step"] for s in out["steps"]] == ["retrieve", "answer"]


def test_eval_hit_rate_on_demo_data():
    config = AgentConfig(docs=["examples/handbook.md", "examples/pricing.csv"])
    agent = Agent(config, build_index(config, "."), api_key="")
    cases = json.loads(open("examples/eval.json", encoding="utf-8").read())
    report = evaluate(agent, cases)
    assert report["total"] == 5
    assert report["hit_rate"] == 1.0


def test_config_round_trip(tmp_path):
    path = tmp_path / "agent.json"
    AgentConfig(name="Test", docs=["a.md"]).save(path)
    loaded = AgentConfig.load(path)
    assert loaded.name == "Test" and loaded.docs == ["a.md"]
