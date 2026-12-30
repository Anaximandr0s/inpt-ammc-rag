"""Vérification des chiffres cités. Extraits réels de communiqués ; aucun appel réseau."""
from types import SimpleNamespace
import pytest
from rag.amounts import find_amounts, source_texts, unverified_amounts
from rag.conversation import rag_turn
from test_agent import FakeLLM
from test_app import app                                                     # fixture de la page
from test_quality import ScriptedLLM

OUMEJRANE = ("• 32 millions de dollars américains pour 100% des actions. En 2023, la production était de 3 000 tonnes "
             "de cuivre métal. Casablanca, le 17 octobre 2024")
MANAGEM = ("Principaux Indicateurs (En MDH) 30/06/2026 30/06/2025 Var en MDH Chiffre d’affaires 11 764 4 422 7 342 "
           "Excédent brut d’exploitation 6 197 1 442 4 755. CHIFFRE D’AFFAIRES CONSOLIDÉ À 11,8 MILLIARDS DE DIRHAMS, "
           "marge de 53 %, contre 33 %. RÉSULTAT NET 3778MDH")


def missing(answer, *texts):
    return [m["amount"] for m in unverified_amounts(answer, dict(enumerate(texts, 1)))]


@pytest.mark.parametrize("text, value, unit", [
    ("32 millions de dollars", 32_000_000, "USD"), ("32 M USD", 32_000_000, "USD"), ("3778MDH", 3_778_000_000, "MAD"),
    ("2 532 M MAD", 2_532_000_000, "MAD"), ("2\u202f532 MMAD", 2_532_000_000, "MAD"), ("46,54 %", 46.54, "%"),
    ("23,8 millions d’euros", 23_800_000, "EUR"), ("30 millions", 30_000_000, None), ("+20 pts", 20, "pt")])
def test_reads_the_usual_ways_to_write_an_amount(text, value, unit):
    amount, = find_amounts(text)
    assert float(amount.value) == value and amount.unit == unit


def test_dates_pages_and_counts_are_not_amounts():
    assert find_amounts("Le 17 octobre 2024, page 3, 5 000 collaborateurs dans 7 pays, S1 2026, 3 marques") == []


@pytest.mark.parametrize("answer", ["Prix : 32 millions de dollars [1].", "Prix : **32 M USD** [1].", "3000 tonnes de cuivre [1].",
                                    "Prix : 0,032 milliard de dollars [1].", "100 % des actions. [1]"])
def test_correct_amounts_pass(answer):
    assert missing(answer, OUMEJRANE) == []


@pytest.mark.parametrize("answer, wrong", [
    ("Prix : 35 millions de dollars [1].", "35 millions de dollars"), ("Prix : 32 millions d'euros [1].", "32 millions d'euros"),
    ("Prix : 32 milliards de dollars [1].", "32 milliards de dollars"), ("17 % des actions [1].", "17 %")])
def test_wrong_amounts_are_reported(answer, wrong):
    assert missing(answer, OUMEJRANE) == [wrong]


def test_tables_and_rounding():
    assert missing("CA de 11 764 MDH contre 4 422 MDH [1], soit 11,8 milliards de dirhams [1].", MANAGEM) == []
    assert missing("Le CA approche 12 milliards de dirhams [1].", MANAGEM) == []
    assert missing("CA de 11 746 MDH [1], résultat net de 3 878 MDH [1].", MANAGEM) == ["11 746 MDH", "3 878 MDH"]


def test_amount_is_checked_in_the_source_of_its_sentence():
    assert missing("Prix : 32 millions de dollars [2]. Marge de 53 % [2].", OUMEJRANE, MANAGEM) == ["32 millions de dollars"]
    assert missing("Prix : 32 millions de dollars.\n\nSource : [1]", OUMEJRANE) == []   # citation en fin de réponse
    assert missing("Prix : 35 millions de dollars.", OUMEJRANE) == []                  # sans citation : autre avertissement


def test_citation_covers_the_other_passages_of_its_document():
    sources = [{"doc_id": "a", "text": "Managem annonce la cession."}, {"doc_id": "a", "text": OUMEJRANE},
               {"doc_id": "b", "text": MANAGEM}, {"kind": "catalogue", "total": 4}]
    texts = source_texts(sources)
    assert sorted(texts) == [1, 2, 3]
    assert unverified_amounts("Prix : 32 millions de dollars [1].", texts) == []          # passage voisin
    assert unverified_amounts("Prix : 35 millions de dollars [1].", texts)
    assert unverified_amounts("Prix : 32 millions de dollars [3].", texts)                # autre document


def test_classic_rag_reports_wrong_amounts():
    hit = {"doc_id": "d", "location": "p. 1", "title": "T", "text": OUMEJRANE, "score": 0.9}
    retriever = SimpleNamespace(retrieve=lambda *args, **kwargs: [hit])
    result = rag_turn("Quel prix ?", [], retriever, ScriptedLLM("Le prix est de 35 millions de dollars [1]."), rewrite=False)
    assert result["unverified"] == [{"amount": "35 millions de dollars", "sources": [1]}]


def test_page_warns_about_a_wrong_shareholding(app, monkeypatch):
    page_test, db = app
    from rag.graph import build_graph
    db.run("""update issuers set profile='{"Principaux actionnaires":
              [{"Dénomination": "Fonds Atlas", "Pourcentage détenu": "60,5%"}]}' where id=2""")
    build_graph(db, [])
    llm = FakeLLM([("relations", '{"entity": "Akdital"}')], "Fonds Atlas détient 60,5 % [1].",
                  [("relations", '{"entity": "Akdital"}')], "Fonds Atlas détient 65 % [1].")
    monkeypatch.setattr("ui.assistant", lambda settings: (SimpleNamespace(reranker=None), llm, None))
    page_test.run()
    next(r for r in page_test.radio if r.label == "Mode").set_value("Assistant intelligent").run()
    page_test.chat_input[0].set_value("Qui détient Akdital ?").run()
    assert not page_test.exception and not page_test.warning
    page_test.chat_input[0].set_value("Combien ?").run()
    assert not page_test.exception and [w.value for w in page_test.warning] == ["65 % : introuvable dans [1], à vérifier."]
