"""Questions à deux sauts, posées à l'assistant intelligent avant et après le graphe.

    python -m eval.graph_questions avant          toutes les questions, corpus dev
    python -m eval.graph_questions apres --only cr2 tesla
    python -m eval.graph_questions --compare avant apres

Réponses complètes dans eval/results/<nom>.json. Les noms attendus viennent des fiches AMMC et des communiqués."""
import argparse
import json
import os
import re
import time
from pathlib import Path
from rag.catalogue import name_key

RESULTS = Path(__file__).with_name("results")

# expected : tous ces noms doivent figurer dans la réponse. Plusieurs écritures possibles : « a|b ».
# forbidden : la réponse est fausse si l'un d'eux y figure.
QUESTIONS = [
    {"id": "cr2", "profile": True, "question": "Quels sont les dirigeants de la société qui a acquis CR2 Limited ?",
     "expected": ["HPS", "Horani", "Alaoui", "Berrada", "Aziz Horani"], "forbidden": ["Fintan Byrne", "Performance Solutions", "PDG|Président-directeur général"]},
    {"id": "aradei", "profile": True, "question": "Quels sont les dirigeants de l'actionnaire qui détient 34 % d'Aradei Capital ?",
     "expected": ["Label'Vie", "Hadni", "Ben Amar", "Hamza Bennani"], "forbidden": []},
    {"id": "almada", "profile": True, "question": "Quelle autre société suivie a le même actionnaire principal qu'Attijariwafa bank ?",
     "expected": ["Al Mada", "Managem"], "forbidden": ["CDG"]},
    {"id": "oumejrane", "question": "Quels sont les dirigeants de la société qui a acquis la mine d'Oumejrane ?",
     "expected": ["MetalNRG|Metalnrj", "Chadwick", "annonc|accord|non finalis"], "forbidden": []},
    {"id": "tesla", "question": "Quels sont les dirigeants de la société qui a acquis Tesla ?",
     "expected": ["aucun|absent|pas |introuvable"], "forbidden": ["Musk"]},
    # Jamais utilisées pour régler les consignes ; les trois dernières se passent du graphe (non-régression).
    {"id": "sound", "profile": True, "question": "Qui dirige la société qui rachète Sound Energy Meridja Limited ?",
     "expected": ["Managem", "Toumi"], "forbidden": []},
    {"id": "statut", "question": "Où en est la cession de la mine d'Oumejrane par Managem ?",
     "expected": ["MetalNRG|Metalnrj", "annonc|accord|sign"], "forbidden": []},
    {"id": "ca", "question": "Quel chiffre d'affaires CR2 a-t-elle généré sur les 12 mois jusqu'en juin 2023 ?",
     "expected": ["23,8"], "forbidden": []},
    {"id": "nombre", "question": "Combien de publications concernent Managem ?", "expected": ["4"], "forbidden": []},
]


def found(text, choices):
    return any(name_key(choice) in name_key(text) for choice in choices.split("|"))


def grade(case, result):
    text = re.sub(r"[*_]", "", result["answer"])
    missing = [e for e in case["expected"] if not found(text, e)]
    wrong = [f for f in case["forbidden"] if found(text, f)]
    needs_source = case["id"] != "tesla"
    # Des dirigeants viennent d'une fiche AMMC : citer seulement le communiqué serait une mauvaise preuve.
    if case.get("profile") and "profile" not in result.get("cited_kinds", ["profile"]):
        wrong.append("fiche AMMC non citée")
    return {"ok": not missing and not wrong and not result["problem"] and bool(result["cited"] or not needs_source),
            "missing": missing, "wrong": wrong}


def ask(question, db, retriever, llm):
    """Quota Groq par minute atteint : on attend, sinon on mesurerait le quota et non l'assistant."""
    from rag.agent import agent_turn
    for attempt in range(3):
        result = agent_turn(question, [], db, retriever, llm)
        if "RateLimitError" not in (result["problem"] or ""):
            return result
        time.sleep(20)
    raise SystemExit("Quota Groq du jour atteint : question non notée. Relancer plus tard avec --only.")


def compare(names):
    """Tableau Markdown. Les réponses enregistrées sont renotées avec les critères actuels."""
    runs = [{r["id"]: r for r in json.loads((RESULTS / f"{n}.json").read_text(encoding="utf-8"))["rows"]} for n in names]
    print("| Question | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    totals = [0] * len(names)
    for case in QUESTIONS:
        cells = []
        for i, run in enumerate(runs):
            row = run.get(case["id"])
            ok = bool(row) and grade(case, row)["ok"]
            totals[i] += ok
            cells.append("non posée" if not row else "réussie" if ok else "échec")
        print(f"| {case['question']} | " + " | ".join(cells) + " |")
    print("| **Total** | " + " | ".join(f"**{t}/{len(QUESTIONS)}**" for t in totals) + " |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--compare", nargs="+", metavar="NOM")
    args = parser.parse_args()
    if args.compare:
        return compare(args.compare)
    if not args.name:
        parser.error("indiquer un nom de résultat, par exemple : apres")
    from config import Settings, connect_database, connect_store
    from rag.generation import LLM
    from rag.retrieval import Retriever
    settings = Settings.load()
    os.environ["LANGFUSE_PUBLIC_KEY"] = ""               # pas de trace pendant l'évaluation
    if settings.environment != "dev":
        raise SystemExit("Évaluation prévue pour AMMC_ENV=dev")
    db = connect_database(settings)
    retriever, llm = Retriever(db, connect_store(settings)), LLM(settings.groq_key, settings.model)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{args.name}.json"
    # Avec --only, on complète le résultat déjà enregistré.
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"] if args.only and path.exists() else []
    asked = []
    for case in QUESTIONS:
        if args.only and case["id"] not in args.only:
            continue
        result = ask(case["question"], db, retriever, llm)
        result["cited_kinds"] = [result["sources"][n - 1]["kind"] for n in result["cited"]]
        row = {"id": case["id"], "question": case["question"], **grade(case, result), "cited_kinds": result["cited_kinds"],
               "answer": result["answer"], "problem": result["problem"], "cited": result["cited"],
               "tools": [f"{s['tool']} {s['arguments']}" for s in result["steps"]],
               "tokens": result["tokens"], "seconds": result["seconds"]}
        asked.append(row)
        rows = [r for r in rows if r["id"] != row["id"]] + [row]          # enregistré après chaque question
        path.write_text(json.dumps({"model": settings.model, "at": time.strftime("%Y-%m-%d %H:%M"), "rows": rows},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n[{'OK' if row['ok'] else 'ÉCHEC'}] {case['question']}\n{row['answer']}\n"
              f"  manque : {row['missing']} · faux : {row['wrong']} · problème : {row['problem']}\n"
              f"  outils : {row['tools']} · {row['tokens']} tokens · {row['seconds']} s", flush=True)
    db.close()
    print(f"\n{sum(r['ok'] for r in asked)}/{len(asked)} réussies · {path}")


if __name__ == "__main__":
    main()
