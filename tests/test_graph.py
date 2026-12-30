"""Graphe : deux sauts, preuves et visibilité. Vraie base PostgreSQL, aucun appel réseau."""
from types import SimpleNamespace
import pytest
from psycopg.types.json import Jsonb
from conftest import add, make_pdf, page
from rag.graph import build_graph, split_name
from rag.tools import relations
from test_agent import FakeLLM, ask
from test_app import app                                                     # fixture de la page

SALE = {"subject": "Akdital", "type": "acquiert", "object": "Compagnie Minière du Rif", "stage": "announced",
        "dated": "2026-03-01", "document_id": "a", "page": 1, "quote": "parle de mine et contient"}


@pytest.fixture
def ctx(setup):
    """Le PDF « a » (Managem) dit qu'Akdital achète la mine ; la fiche d'Akdital donne sa dirigeante."""
    db, storage, store, worker = setup
    add(db, storage, "a", make_pdf(page("mine")))
    worker.run()
    db.run("update issuers set profile=%s where id=2", (Jsonb({
        "Dirigeants": [{"Dénomination": "Sara Alami", "Fonction": "PDG"}],
        "Principaux actionnaires": [{"Dénomination": "Flottant", "Pourcentage détenu": "40%"},
                                    {"Dénomination": "Fonds Atlas", "Date": "31/12/2025", "Pourcentage détenu": "60%"}]}),))
    build_graph(db, [SALE])
    return SimpleNamespace(db=db, filters={}, sources=[], setup=setup, retriever=None)


def links(ctx, name="la mine du Rif"):
    ctx.sources = []
    return [r["relation"] for r in relations(ctx, name)["relations"]]


@pytest.mark.parametrize("text, expected", [
    ("Imad Toumi", ("Imad Toumi", None)),
    ("Mohamed Horani : Pt du CA", ("Mohamed Horani", "Pt du CA")),
    ("SIGER représentée par Karim Khettouch", ("SIGER", "représentée par Karim Khettouch")),
    ("Moma Nguer (administrateur indépendant)", ("Moma Nguer", "administrateur indépendant")),
    ("Caisse Marocaine de Retraite (CMR)", ("Caisse Marocaine de Retraite (CMR)", None))])
def test_split_name(text, expected):
    assert split_name(text) == expected


def test_two_hops_with_one_source_per_proof(ctx):
    found = relations(ctx, "la mine du Rif")
    assert found["start"] == "Compagnie Minière du Rif"
    by_link = {r["relation"]: r for r in found["relations"]}
    sale, boss = by_link["Akdital a annoncé l'acquisition, non confirmée ici, de Compagnie Minière du Rif"], by_link["Sara Alami dirige Akdital"]
    assert "seulement annoncée" in found["warning"] and "01/03/2026" in found["warning"]
    assert sale["date"].isoformat() == "2026-03-01" and boss["detail"] == "Président-directeur général"
    assert "Fonds Atlas détient Akdital" in by_link and not any("Flottant" in link for link in by_link)
    assert ctx.sources[sale["source"] - 1]["doc_id"] == "a" and ctx.sources[sale["source"] - 1]["pages"] == [1]
    assert ctx.sources[boss["source"] - 1]["issuer"] == "Akdital" and len(ctx.sources) == 2


def test_completed_deal_replaces_the_announcement(ctx):
    build_graph(ctx.db, [SALE, {**SALE, "stage": "completed", "dated": "2026-06-01"}])
    assert [link for link in links(ctx) if "Rif" in link] == ["Akdital a acquis Compagnie Minière du Rif"]
    assert "warning" not in relations(ctx, "la mine du Rif")


def test_unknown_or_ambiguous_name_is_refused(ctx):
    with pytest.raises(ValueError, match="absent du graphe"):
        relations(ctx, "Tesla")
    build_graph(ctx.db, [SALE, {**SALE, "object": "Compagnie Minière du Rif Nord"}])
    with pytest.raises(ValueError, match="ambigu"):
        relations(ctx, "Rif")
    assert links(ctx, "Compagnie Minière du Rif")                              # le nom exact lève l'ambiguïté


@pytest.mark.parametrize("change", ["withdrawn_at=now()", "reserved=true"])
def test_hidden_document_hides_its_relations(ctx, change):
    ctx.db.run(f"update documents set {change} where id='a'")
    assert links(ctx) == []


def test_new_version_without_the_quote_hides_the_relation(ctx):
    db, storage, store, worker = ctx.setup
    add(db, storage, "a", make_pdf(page("dividende")))
    assert links(ctx)                                                         # l'ancienne version reste active
    worker.run()
    assert links(ctx) == []


def test_page_filters_apply(ctx):
    ctx.filters = {"issuers": [1]}                                            # Managem : le PDF, pas la fiche d'Akdital
    assert len(links(ctx)) == 1 and "acquisition" in links(ctx)[0]
    ctx.filters = {"categories": ["etats_financiers"]}
    assert links(ctx) == []


def test_rebuild_is_idempotent_and_skips_missing_documents(ctx):
    count = lambda: ctx.db.row("select (select count(*) from relations) as r, (select count(*) from entities) as e")
    before = count()
    total, absent = build_graph(ctx.db, [SALE, {**SALE, "document_id": "inconnu"}])
    assert count() == before and total == before["r"] and len(absent) == 1


def test_agent_cites_the_graph(ctx):
    result = ask(ctx, FakeLLM([("relations", '{"entity": "mine du Rif"}')], "Akdital [1], dirigée par Sara Alami [2]."))
    assert result["cited"] == [1, 2] and not result["invalid_citations"] and not result["problem"]


def test_page_shows_profile_source(app, monkeypatch):
    page_test, db = app
    db.run("""update issuers set fetched_at='2026-12-23', profile='{"Dirigeants": [{"Dénomination": "Sara Alami"}]}' where id=2""")
    build_graph(db, [])
    llm = FakeLLM([("relations", '{"entity": "Akdital"}')], "Sara Alami [1].")
    monkeypatch.setattr("ui.assistant", lambda settings: (SimpleNamespace(reranker=None), llm, None))
    page_test.run()
    next(r for r in page_test.radio if r.label == "Mode").set_value("Assistant intelligent").run()
    page_test.chat_input[0].set_value("Qui dirige Akdital ?").run()
    shown = " ".join(m.value for m in page_test.markdown)
    assert not page_test.exception and "Fiche AMMC de Akdital" in shown and "23/12/2026" in shown
