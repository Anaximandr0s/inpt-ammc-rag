"""Calcul financier. Chiffres réels des communiqués du 1er semestre 2026 ; aucun appel réseau."""
import json
from types import SimpleNamespace
import pytest
from conftest import add, make_pdf
from rag.calculation import compute, read_period
from rag.retrieval import Retriever
from test_agent import FakeLLM, ask
from test_app import app                                                     # fixture de la page

MANAGEM = ("Principaux Indicateurs (En MDH) 30/06/2026 30/06/2025 Var en MDH Chiffre d’affaires 11 764 4 422 7 342 "
           "Excédent brut d’exploitation 6 197 1 442 4 755 Résultat financier -109 -118 9 Marge 53 % contre 33 %")
SOURCES = [{"text": MANAGEM}, {"text": "Prix : 32 millions de dollars en 2024, 0 MDH en 2023, 120 MDH en 2024. CA annuel 2025 : 9 500 MDH"},
           {"kind": "catalogue", "total": 4}]


def value(number, unit="MDH", period="S1 2026", source=1):
    return {"value": number, "unit": unit, "period": period, "source": source}


def run(operation, first, second):
    return compute(operation, first, second, SOURCES)["result"]


def test_results_match_the_press_release():
    assert run("evolution", value("4 422", period="S1 2025"), value("11 764")) == "+166,0 %"        # publié : 166 %
    assert run("evolution", value("1442", period="S1 2025"), value("6 197")) == "+329,8 %"          # publié : plus de 300 %
    assert run("ecart", value("1 442", period="S1 2025"), value("6 197")) == "+4 755 MDH"           # publié : 4 755
    assert run("part", value("6 197"), value("11 764")) == "52,7 %"                                 # publié : 53 %
    assert run("ecart", value("33", "%", "S1 2025"), value("53", "%")) == "+20,0 points"            # publié : +20 points
    assert run("ecart", value("-118", period="S1 2025"), value("-109")) == "+9 MDH"                 # publié : 9


@pytest.mark.parametrize("operation, first, second, reason", [
    ("evolution", value("32", "millions de dollars", "2024", 2), value("120", period="2024", source=2), "Unités différentes"),
    ("evolution", value("9 500", period="2025", source=2), value("11 764"), "non comparables"),
    ("evolution", value("0", period="2023", source=2), value("120", period="2024", source=2), "Base nulle"),
    ("evolution", value("-118", period="S1 2025"), value("-109"), "négative"),
    ("evolution", value("11 764"), value("4 422", period="S1 2025"), "la plus ancienne"),
    ("evolution", value("33", "%", "S1 2025"), value("53", "%"), "en points"),
    ("part", value("1 442", period="S1 2025"), value("11 764"), "une seule période"),
    ("evolution", value("4 522", period="S1 2025"), value("11 764"), "introuvable dans la source [1]"),
    ("evolution", value("4 422", period="S1 2025", source=9), value("11 764"), "introuvable dans la source [9]"),
    ("part", value("6 197", source=3), value("11 764"), "introuvable dans la source [3]"),
    ("ecart", value("118", period="S1 2025"), value("-109"), "Signe différent"),
    ("evolution", value("4 422", period=""), value("11 764"), "Donnée manquante"),
    ("evolution", value("4 422", "", "S1 2025"), value("11 764"), "Donnée manquante"),
    ("evolution", value("4 422", period="l'an dernier"), value("11 764"), "Période illisible"),
    ("produit", value("4 422", period="S1 2025"), value("11 764"), "Opération inconnue")])
def test_refusals(operation, first, second, reason):
    with pytest.raises(ValueError) as error:
        run(operation, first, second)
    assert reason in str(error.value)


@pytest.mark.parametrize("text, expected", [
    ("2025", ("année", 2025)), ("exercice 2025", ("année", 2025)), ("S1 2026", ("S1", 2026)), ("1er semestre 2026", ("S1", 2026)),
    ("premier semestre 2026", ("S1", 2026)), ("T3 2026", ("T3", 2026)), ("3ème trimestre 2026", ("T3", 2026)),
    ("30/06/2026", ("mois 6", 2026)), ("fin juin 2026", ("mois 6", 2026))])
def test_read_period(text, expected):
    assert read_period(text) == expected


CALL = json.dumps({"operation": "evolution", "label": "EBE de Managem", "first": value("1 442", period="S1 2025"),
                   "second": value("6 197")})


@pytest.fixture
def ctx(setup):
    db, storage, store, worker = setup
    add(db, storage, "a", make_pdf("Comptes de la mine, en MDH. EBE S1 2026 : 6 197 MDH. EBE S1 2025 : 1 442 MDH. Texte lisible."))
    worker.run()
    return SimpleNamespace(db=db, retriever=Retriever(db, store))


def test_agent_searches_then_calculates(ctx):
    search = [("search_passages", '{"query": "mine", "top_k": 1}')]
    good = ask(ctx, FakeLLM(search, [("calculate", CALL)], "L'EBE progresse de 329,8 % [2]."))
    assert good["cited"] == [2] and good["unverified"] == [] and good["sources"][1]["inputs"] == [1]
    wrong = ask(ctx, FakeLLM(search, [("calculate", CALL)], "L'EBE progresse de 429,8 % [2]."))
    assert wrong["unverified"] == [{"amount": "429,8 %", "sources": [2]}]


def test_calculation_before_search_is_refused(ctx):
    result = ask(ctx, FakeLLM([("calculate", CALL)], "Je ne peux pas calculer."))
    assert "introuvable" in result["steps"][0]["result"]["error"] and result["sources"] == []


def test_page_shows_the_formula(app, monkeypatch):
    page_test, db = app
    source = {"kind": "calculation", "label": "EBE de Managem", "formula": "(6 197 MDH − 1 442 MDH) / 1 442 MDH",
              "result": "+329,8 %", "inputs": [1], "text": "+329,8 %"}
    monkeypatch.setattr("rag.agent.FUNCTIONS", {"calculate": lambda ctx, **k: ctx.sources.append(source) or {"source": 1}})
    monkeypatch.setattr("ui.assistant", lambda settings: (SimpleNamespace(reranker=None), FakeLLM([("calculate", CALL)], "+329,8 % [1]."), None))
    page_test.run()
    next(r for r in page_test.radio if r.label == "Mode").set_value("Assistant intelligent").run()
    page_test.chat_input[0].set_value("Évolution de l'EBE ?").run()
    shown = " ".join(m.value for m in page_test.markdown)
    assert not page_test.exception and not page_test.warning and "(6 197 MDH − 1 442 MDH) / 1 442 MDH = +329,8 %" in shown
