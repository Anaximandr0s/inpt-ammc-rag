"""Le contrôle des chiffres, mesuré sur les passages réels du corpus. Aucun appel au modèle.

    python -m eval.amounts

Chaque montant d'un passage est cité tel quel (il doit passer), puis avec un chiffre modifié, puis avec une autre
devise (il doit être signalé). Un montant modifié qui existe ailleurs dans le passage n'est pas compté."""
import random
from rag.amounts import find_amounts, same_amount, unverified_amounts

SWAP = {"MAD": "millions d'euros", "USD": "millions d'euros", "EUR": "millions de dollars"}


def change_digit(text, rng):
    """Remplace le premier chiffre significatif : 32 → 72."""
    position = next(i for i, c in enumerate(text) if c.isdigit() and c != "0")
    return text[:position] + rng.choice([d for d in "123456789" if d != text[position]]) + text[position + 1:]


def measure(texts, seed=0):
    rng, counts = random.Random(seed), {"exacts": [0, 0], "modifiés": [0, 0], "autre devise": [0, 0]}
    flagged = lambda amount, text: bool(unverified_amounts(f"Valeur : {amount} [1].", {1: text}))
    for text in texts:
        known = find_amounts(text)
        for amount in known:
            if not amount.value:
                continue
            counts["exacts"][0] += 1
            counts["exacts"][1] += not flagged(amount.text, text)
            wrong = change_digit(amount.text, rng)
            if not any(same_amount(w, k) for w in find_amounts(wrong) for k in known):
                counts["modifiés"][0] += 1
                counts["modifiés"][1] += flagged(wrong, text)
            if amount.unit in SWAP and "million" in amount.text.lower():
                counts["autre devise"][0] += 1
                counts["autre devise"][1] += flagged(f"{amount.number} {SWAP[amount.unit]}", text)
    return counts


def main():
    from config import Settings, connect_database
    db = connect_database(Settings.load())
    texts = [r["text"] for r in db.rows("select text from active_passages order by chunk_id")]
    db.close()
    counts = measure(texts)
    print(f"{len(texts)} passages\n\n| Montant cité | Attendu | Correct |\n|---|---|---:|")
    for name, (total, right) in counts.items():
        print(f"| {name} | {'accepté' if name == 'exacts' else 'signalé'} | {right}/{total} ({100 * right / max(total, 1):.1f} %) |")


if __name__ == "__main__":
    main()
