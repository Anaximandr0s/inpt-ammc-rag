"""Vérification des chiffres : un montant ou un pourcentage cité [n] figure-t-il dans la source n ?

Contrôle déterministe, sans appel au modèle. Il porte sur le nombre et l'unité, pas sur le sens de la phrase."""
import re
from dataclasses import dataclass
from decimal import Decimal
from rag.citations import cited_numbers

NUMBER = r"(?<![\d.,])(?P<number>(?:\d{1,3}(?: \d{3})+|\d+)(?:[.,]\d+)?)"
UNIT = (r" ?(?:(?P<percent>%|(?i:pour cent)\b)|(?P<points>(?i:points?|pts?)\b)|"
        r"(?P<scale>(?i:milliards?|millions?|milliers|mrds?|mds?)|M|[Kk])? ?(?:(?i:de |d'))?"
        r"(?P<currency>(?i:mad|dhs?|dirhams?|usd|us\$|\$|dollars?|eur|€|euros?|tonnes?))?(?!\w))")
AMOUNT = re.compile(NUMBER + UNIT)
SCALES = {"k": 10**3, "milliers": 10**3, "m": 10**6, "million": 10**6, "millions": 10**6,
          "md": 10**9, "mds": 10**9, "mrd": 10**9, "mrds": 10**9, "milliard": 10**9, "milliards": 10**9}
CURRENCIES = {"mad": "MAD", "dh": "MAD", "dhs": "MAD", "dirham": "MAD", "dirhams": "MAD", "usd": "USD", "us$": "USD",
              "$": "USD", "dollar": "USD", "dollars": "USD", "eur": "EUR", "€": "EUR", "euro": "EUR", "euros": "EUR",
              "tonne": "t", "tonnes": "t"}


@dataclass(frozen=True)
class Amount:
    text: str            # tel qu'écrit : « 32 millions de dollars »
    number: str          # « 32 »
    value: Decimal       # 32 000 000
    step: Decimal        # plus petit écart visible à cette précision : 1 000 000
    unit: str | None     # MAD, USD, EUR, t, %, pt, ou None (« 32 millions »)


def clean(text):
    text = re.sub(r"[\s\u00a0\u202f\u2009]+", " ", text.replace("’", "'"))
    return re.sub(r"[*_\\]", "", text)


def find_amounts(text):
    """Les nombres suivis d'une unité. Une année, une page ou un rang n'en a pas : ignorés."""
    found = []
    for match in AMOUNT.finditer(clean(text)):
        scale = (match["scale"] or "").lower()
        unit = "%" if match["percent"] else "pt" if match["points"] else CURRENCIES.get((match["currency"] or "").lower())
        if not scale and not unit:
            continue
        digits = match["number"].replace(" ", "").replace(",", ".")
        decimals = len(digits.partition(".")[2])
        factor = SCALES.get(scale, 1)
        found.append(Amount(match[0].strip(), match["number"], Decimal(digits) * factor, Decimal(factor) / 10**decimals, unit))
    return found


def same_amount(claimed, known):
    """Même valeur, ou arrondi correct d'une valeur plus précise ; jamais deux unités différentes."""
    if claimed.unit != known.unit and (claimed.unit and known.unit or {"%", "pt", "t"} & {claimed.unit, known.unit}):
        return False
    gap = abs(claimed.value - known.value)
    return gap == 0 or (known.step < claimed.step and gap <= claimed.step / 2)


def in_table(claimed, text):
    """Dans un tableau, l'unité est dans l'en-tête : on accepte le nombre seul.
    Un entier court ou une année ne prouve rien : c'est peut-être une page ou une date."""
    digits = claimed.number.replace(" ", "")
    if re.fullmatch(r"\d{1,2}|(19|20)\d\d", digits):
        return False
    whole, _, decimals = digits.replace(",", ".").partition(".")
    pattern = r"(?<![\d.,])" + " ?".join(re.findall(r"\d{1,3}(?=(?:\d{3})*$)", whole)) + (rf"[.,]{decimals}" if decimals else "")
    for match in re.finditer(pattern + r"(?!\d|[.,]\d)", text):
        unit = AMOUNT.match(text, match.start())
        if not unit or not (unit["percent"] or unit["points"] or unit["scale"] or unit["currency"]):
            return True
    return False


def is_supported(claimed, text):
    text = clean(text)
    return any(same_amount(claimed, known) for known in find_amounts(text)) or in_table(claimed, text)


def source_texts(sources):
    """{numéro: texte à comparer}. Une citation vaut pour tous les passages retrouvés du même document : le modèle cite
    souvent le passage voisin de celui qui contient le chiffre. Une source sans texte (comptage) est ignorée."""
    texts = {}
    for source in sources:
        if source.get("doc_id"):
            texts[source["doc_id"]] = f"{texts.get(source['doc_id'], '')}\n{source['text']}"
    return {n: texts.get(source.get("doc_id"), source.get("text")) for n, source in enumerate(sources, 1) if source.get("text")}


def unverified_amounts(answer, sources):
    """sources = {numéro: texte}. Renvoie les montants absents des sources citées dans la même phrase
    (à défaut, de toutes les sources citées) : [{"amount": "35 millions de dollars", "sources": [1]}]."""
    everywhere = [n for n in cited_numbers(answer) if n in sources]
    missing = []
    # « … dollars. [1] » : la citation placée après le point appartient à la phrase.
    for sentence in re.split(r"\n|(?<=[.!?\]]) +(?=[A-ZÀ-Ý«*-])", answer or ""):
        cited = [n for n in cited_numbers(sentence) if n in sources] or everywhere
        for amount in find_amounts(sentence) if cited else []:
            item = {"amount": amount.text, "sources": cited}
            if item not in missing and not any(is_supported(amount, sources[n]) for n in cited):
                missing.append(item)
    return missing
