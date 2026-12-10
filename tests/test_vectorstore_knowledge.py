import pytest

from app.datastore import Workspace
from app.knowledge import KnowledgeBase, chunk_text, schema_cards
from app.vectorstore import HybridStore, IndexMismatchError, Item, make_item_id
from scripts.make_sample_data import generate
from tests.conftest import FakeEmbedder


def _item(kind, text, **meta):
    return Item(make_item_id(kind, text), text, kind, meta)


def test_hybrid_search_finds_relevant_item_and_filters_by_kind():
    store = HybridStore(FakeEmbedder())
    store.add(
        [
            _item("schema", "Column customers.monthly_spend monthly spend in dollars"),
            _item("schema", "Column orders.discount_pct discount percentage applied to an order"),
            _item("glossary", "Churn means a customer cancelled their subscription"),
            _item("example", "How many customers churned", sql="SELECT COUNT(*) FROM customers WHERE churned=1"),
        ]
    )
    hits = store.search("discount percentage", k=2, kinds={"schema"})
    assert hits[0].item.text.startswith("Column orders.discount_pct")
    assert all(h.item.kind == "schema" for h in hits)
    for mode in ("dense", "bm25", "hybrid"):
        assert store.search("what does churn mean", k=1, mode=mode)[0].item.kind == "glossary"
    assert store.search("anything", k=3, kinds={"nonexistent"}) == []
    assert store.search("   ", k=3) == []


def test_snake_case_tokens_match_plain_words():
    store = HybridStore(FakeEmbedder())
    store.add([_item("schema", "Column t.monthly_spend"), _item("schema", "Column t.region")])
    assert store.search("monthly spend", k=1, mode="bm25")[0].item.text.endswith("monthly_spend")


def test_dedupe_remove_and_persistence(tmp_path):
    store = HybridStore(FakeEmbedder(), tmp_path / "idx")
    a, b = _item("schema", "alpha table"), _item("example", "beta question", sql="SELECT 1")
    assert store.add([a, a, b]) == 2
    assert store.add([a]) == 0
    store.save()
    loaded = HybridStore.load(tmp_path / "idx", FakeEmbedder())
    assert len(loaded) == 2 and loaded.count_kind("example") == 1
    assert loaded.search("beta", k=1)[0].item.meta["sql"] == "SELECT 1"
    assert loaded.remove_kind("schema") == 1 and len(loaded) == 1
    assert loaded.search("alpha", k=3, mode="bm25") == []


def test_index_built_with_other_embedder_is_rejected(tmp_path):
    store = HybridStore(FakeEmbedder(), tmp_path / "idx")
    store.add([_item("schema", "alpha")])
    store.save()

    class Other(FakeEmbedder):
        name = "other-model"

    with pytest.raises(IndexMismatchError):
        HybridStore.load(tmp_path / "idx", Other())


def test_chunk_text_makes_progress_and_respects_size():
    text = ("Revenue is recognised monthly. " * 120).strip()
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 3 and all(len(c) <= 300 for c in chunks)
    assert chunk_text("   ") == []
    assert chunk_text("short") == ["short"]
    with pytest.raises(ValueError):
        chunk_text("x", chunk_size=10, overlap=10)


def test_knowledge_base_schema_glossary_and_examples(tmp_path):
    ws = Workspace.create(tmp_path / "ws", "w", "demo")
    ws.load_files(generate(tmp_path / "s", n_customers=200))
    kb = KnowledgeBase(HybridStore(FakeEmbedder(), tmp_path / "kb"))
    n = kb.rebuild_schema(ws.schema())
    assert n == len(schema_cards(ws.schema())) > 20
    assert kb.rebuild_schema(ws.schema()) == n  # rebuild is idempotent

    assert kb.add_glossary_text("Churn is defined as a customer who cancelled within 90 days.", "glossary.md") == 1
    assert kb.add_example("churn rate by plan", "SELECT plan, AVG(churned) FROM customers GROUP BY plan")
    assert not kb.add_example("churn rate by plan", "SELECT 1")  # same question is not duplicated
    assert not kb.add_example("", "SELECT 1")

    retrieved = kb.retrieve("churn rate by plan")
    assert retrieved["examples"][0].meta["sql"].startswith("SELECT plan")
    assert "glossary" in kb.format_context(retrieved).lower()
    assert any("plan" in it.text for it in retrieved["schema"])
