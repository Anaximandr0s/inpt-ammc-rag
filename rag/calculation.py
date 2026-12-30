"""Calcul financier : une évolution, un écart ou une part, fait par Python et non par le modèle.

Un calcul est refusé si une valeur n'est pas dans sa source, si les unités diffèrent, si les périodes ne sont pas
comparables ou si la base est nulle ou négative."""
import re
import unicodedata
from decimal import ROUND_HALF_UP, Decimal
from rag.amounts import clean, find_amounts, is_supported

MONTHS = ["janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout", "septembre", "octobre", "novembre", "decembre"]


def read_period(text):
    """« S1 2026 », « 1er semestre 2026 » → (« S1 », 2026). Deux périodes se comparent si le premier élément est le même."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", str(text).lower()) if not unicodedata.combining(c))
    years = set(re.findall(r"(?<!\d)(?:19|20)\d\d(?!\d)", plain))
    if len(years) != 1:
        raise ValueError(f"Période illisible : « {text} ». Exemples : 2025, S1 2025, T3 2025, 30/06/2025.")
    plain = plain.replace("premier", "1").replace("second ", "2 ").replace("deuxieme", "2").replace("troisieme", "3").replace("quatrieme", "4")
    kind = "année"
    if found := re.search(r"\b([st])([1-4])\b|\b([1-4]) ?(?:er|e|eme|nd)? (semestre|trimestre)", plain):
        kind = (found[1] or found[4][0]).upper() + (found[2] or found[3])
    elif found := re.search(r"\b\d\d?/(\d\d?)/\d{4}", plain):
        kind = f"mois {int(found[1])}"
    elif found := re.search("|".join(MONTHS), plain):
        kind = f"mois {MONTHS.index(found[0]) + 1}"
    return kind, int(years.pop())


def read_value(item, sources):
    """Une valeur annoncée par le modèle, contrôlée dans sa source. Renvoie (montant, signe, période)."""
    missing = [f for f in ("value", "unit", "period", "source") if item.get(f) in (None, "")]
    if missing:
        raise ValueError(f"Donnée manquante : {', '.join(missing)}. Pas de calcul sans valeur, unité, période et source.")
    written = clean(str(item["value"])).strip()
    negative = written[0] in "-−–"
    found = find_amounts(f"{written.lstrip('+-−– ')} {item['unit']}")
    if len(found) != 1:
        raise ValueError(f"Valeur ou unité illisible : « {item['value']} {item['unit']} ». Exemple : « 1 442 » et « MDH ».")
    amount, number = found[0], int(item["source"])
    text = sources[number - 1].get("text") if 1 <= number <= len(sources) else None
    if not text or not is_supported(amount, text):
        raise ValueError(f"{amount.text} est introuvable dans la source [{number}]. Chercher d'abord la valeur.")
    signs = [bool(m[1]) for m in re.finditer(r"([-−–] ?|\()?(?<![\d.,])" + re.escape(amount.number) + r"(?![\d]|[.,]\d)", clean(text))]
    if signs and all(signs) != negative and (negative or all(signs)):
        raise ValueError(f"Signe différent dans la source [{number}] pour {amount.text}.")
    return amount, -amount.value if negative else amount.value, read_period(item["period"])


def french(value, decimals=1, signed=True):
    rounded = value.quantize(Decimal(1).scaleb(-decimals), ROUND_HALF_UP)
    text = f"{rounded:{'+' if signed and rounded else ''},f}"
    return text.replace(",", " ").replace(".", ",").replace("-", "−")


def compute(operation, first, second, sources):
    """Renvoie {"result", "formula"} ou lève une ValueError lisible par le modèle."""
    (a, start, period_a), (b, end, period_b) = read_value(first, sources), read_value(second, sources)
    if a.unit != b.unit:
        raise ValueError(f"Unités différentes : {a.text} et {b.text}. Aucun calcul.")
    if period_a[0] != period_b[0]:
        raise ValueError(f"Périodes non comparables : {first['period']} et {second['period']}. Aucun calcul.")
    shown = [f"{'−' if value < 0 else ''}{amount.text}" for amount, value in ((a, start), (b, end))]
    if operation == "evolution":
        if a.unit in ("%", "pt"):
            raise ValueError("Pour deux pourcentages, utiliser « ecart » : le résultat est en points.")
        if period_a[1] >= period_b[1]:
            raise ValueError("Pour une évolution, first est la période la plus ancienne et second la plus récente.")
        if start <= 0:
            raise ValueError("Base nulle ou négative : un pourcentage d'évolution n'a pas de sens. Utiliser « ecart ».")
        return {"result": french(100 * (end - start) / start) + " %", "formula": f"({shown[1]} − {shown[0]}) / {shown[0]}"}
    if operation == "ecart":
        if a.unit == "%":
            return {"result": french(end - start) + " points", "formula": f"{shown[1]} − {shown[0]}"}
        factor = b.value / Decimal(b.number.replace(" ", "").replace(",", ".")) if b.value else Decimal(1)
        gap = (end - start) / factor
        decimals = max(0, -gap.normalize().as_tuple().exponent)
        return {"result": f"{french(gap, min(decimals, 3))} {b.text[len(b.number):].strip()}", "formula": f"{shown[1]} − {shown[0]}"}
    if operation == "part":
        if period_a != period_b:
            raise ValueError("Une part se calcule sur une seule période. Aucun calcul.")
        if end <= 0:
            raise ValueError("Total nul ou négatif : aucun calcul.")
        return {"result": french(100 * start / end, signed=False) + " %", "formula": f"{shown[0]} / {shown[1]}"}
    raise ValueError("Opération inconnue : evolution, ecart ou part.")
