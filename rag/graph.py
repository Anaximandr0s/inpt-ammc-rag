"""Graphe de relations dans PostgreSQL : qui dirige, administre, détient, acquiert ou cède quoi.

    python -m rag.graph        reconstruit le graphe du corpus dev (relançable, aucun embedding)

Deux sources : les fiches AMMC déjà en base (issuers.profile) et rag/operations.json, relu à la main.
Une relation tirée d'un PDF n'est visible que si sa citation figure dans la version active du document."""
import json
import re
from datetime import datetime
from pathlib import Path
from rag.catalogue import name_key

OPERATIONS = Path(__file__).with_name("operations.json")
ALIASES = {"MetalNRG Plc": ["Metalnrj PLC"], "Compagnie Minière d'Oumejrane": ["mine d'Oumejrane"], "CR2 Limited": ["CR2"]}
NOT_AN_ENTITY = re.compile(r"flottant|autres actionnaires|salariés", re.I)
FUNCTIONS = {"PDG": "Président-directeur général", "DG": "Directeur général", "Pt du CA": "Président du conseil d'administration",
             "DAF": "Directeur administratif et financier", "DF": "Directeur financier"}     # sinon le modèle devine
GENERIC_WORDS = {"de", "du", "des", "la", "le", "les", "l", "d", "societe", "compagnie", "miniere", "mine", "groupe",
                 "sa", "plc", "limited", "ltd"}

# Relations visibles : fiche AMMC, ou citation présente dans la version active. Puis un parcours à deux sauts.
WALK = """
with recursive visible as (
    select r.*, null::text as chunk_id from relations r
    where r.issuer_id is not null and (%(issuers)s::int[] is null or r.issuer_id = any(%(issuers)s))
      and %(categories)s::text[] is null and %(years)s::int[] is null
      and %(date_from)s::date is null and %(date_to)s::date is null       -- une fiche n'a ni type ni date de publication
    union all
    select r.*, proof.id from relations r
    join documents d on d.id = r.document_id and not d.reserved and d.withdrawn_at is null
    left join publications p on p.id = d.publication_id
    join lateral (select c.id from chunk_locations l join chunks c on c.id = l.chunk_id
                  where l.version_id = d.current_version_id and l.page = r.page
                    and position(r.quote in regexp_replace(c.text, '[\\s\u00a0\u202f]+', ' ', 'g')) > 0
                  order by l.part limit 1) proof on true
    where (%(issuers)s::int[] is null or d.issuer_id = any(%(issuers)s))
      and (%(categories)s::text[] is null or d.category = any(%(categories)s))
      and (%(years)s::int[] is null or p.reporting_year = any(%(years)s))
      and (%(date_from)s::date is null or p.published_at >= %(date_from)s)
      and (%(date_to)s::date is null or p.published_at <= %(date_to)s)
), reached (entity_id, hop) as (
    select %(start)s::bigint, 0
    union
    select case when v.subject_id = w.entity_id then v.object_id else v.subject_id end, w.hop + 1
    from reached w join visible v on w.entity_id in (v.subject_id, v.object_id) where w.hop < 1
)
select v.*, s.name as subject, o.name as object, min(w.hop) + 1 as hop
from reached w join visible v on w.entity_id in (v.subject_id, v.object_id)
join entities s on s.id = v.subject_id join entities o on o.id = v.object_id
group by v.id, v.subject_id, v.type, v.object_id, v.detail, v.stage, v.dated, v.issuer_id, v.document_id, v.page,
         v.quote, v.chunk_id, s.name, o.name
order by hop, v.dated desc nulls last, v.id"""


def split_name(text):
    """« SIGER représentée par Karim Khettouch » → (« SIGER », « représentée par Karim Khettouch »)."""
    found = re.match(r"(.+?)\s*(?::\s*(.+)|\((administrateur[^)]*|ex [^)]*)\)|(représentée? par .+))$", text.strip())
    if not found:
        return text.strip(), None
    return found[1].strip(), next(g for g in found.groups()[1:] if g).strip()


def profile_relations(issuer):
    """Les trois listes de la fiche AMMC : dirigeants, administrateurs, actionnaires."""
    profile = issuer["profile"] or {}
    for key, kind in (("Dirigeants", "dirige"), ("Membres de l'organe de gouvernance", "administre"),
                      ("Principaux actionnaires", "détient")):
        rows = profile.get(key)
        for row in rows if isinstance(rows, list) else []:
            name, note = split_name(row.get("Dénomination") or "")
            if not name_key(name) or NOT_AN_ENTITY.match(name):
                continue
            detail = row.get("Fonction") or row.get("Pourcentage détenu") or note
            detail = FUNCTIONS.get(detail, detail)
            dated = None
            if kind == "détient" and re.fullmatch(r"\d\d/\d\d/\d{4}", row.get("Date") or ""):
                dated = datetime.strptime(row["Date"], "%d/%m/%Y").date()
            yield {"subject": name, "type": kind, "object": issuer["name"], "detail": detail, "dated": dated,
                   "issuer_id": issuer["id"]}


def build_graph(db, operations=None):
    """Reconstruit tout en une transaction. Renvoie (relations, opérations dont le document est absent)."""
    operations = json.loads(OPERATIONS.read_text(encoding="utf-8")) if operations is None else operations
    issuers = db.rows("select id, name, aliases, profile from issuers order by id")
    documents = {r["id"] for r in db.rows("select id from documents")}
    absent = [o for o in operations if o["document_id"] not in documents]
    rows = [r for issuer in issuers for r in profile_relations(issuer)] + [o for o in operations if o not in absent]
    with db.transaction() as conn:
        conn.execute("delete from relations")
        conn.execute("delete from entities")
        ids = {}

        def entity(name, aliases=(), issuer_id=None):
            if name_key(name) not in ids:
                row = conn.execute("insert into entities (name, key, aliases, issuer_id) values (%s, %s, %s, %s) returning id",
                                   (name, name_key(name), list(aliases), issuer_id)).fetchone()
                for known in (name, *aliases):
                    ids.setdefault(name_key(known), row["id"])
            return ids[name_key(name)]

        for issuer in issuers:
            entity(issuer["name"], issuer["aliases"], issuer["id"])
        for row in rows:
            subject, target = (entity(row[side], ALIASES.get(row[side], ())) for side in ("subject", "object"))
            fields = {f: row.get(f) for f in ("type", "detail", "stage", "dated", "issuer_id", "document_id", "page", "quote")}
            conn.execute(f"""insert into relations (subject_id, object_id, {', '.join(fields)})
                             values (%s, %s, {', '.join(['%s'] * len(fields))})""", (subject, target, *fields.values()))
    return len(rows), absent


def words(name):
    parts = re.findall(r"\w+", re.sub(r"['’]", " ", name))
    return {key for key in map(name_key, parts) if key} - GENERIC_WORDS


def find_entity(db, name):
    """Nom exact, sinon tous les mots importants : « la mine d'Oumejrane » → Compagnie Minière d'Oumejrane."""
    rows = db.rows("select id, name, aliases from entities order by name")
    exact = [r for r in rows if name_key(name) in [name_key(n) for n in (r["name"], *r["aliases"])]]
    asked = words(name)
    found = exact or [r for r in rows if asked and any(asked <= words(n) for n in (r["name"], *r["aliases"]))]
    if not found:
        raise ValueError(f"« {name} » est absent du graphe. Essayer search_passages.")
    if len(found) > 1:
        raise ValueError(f"« {name} » est ambigu : {', '.join(r['name'] for r in found[:10])}")
    return found[0]


def walk(db, start, filters):
    """Relations à un ou deux sauts de l'entité de départ."""
    return db.rows(WALK, {**{f: filters.get(f) or None for f in ("issuers", "categories", "years", "date_from", "date_to")},
                          "start": start})


def main():
    from config import Settings, connect_database
    settings = Settings.load()
    if settings.environment != "dev":
        raise SystemExit("Le graphe se construit en dev uniquement : AMMC_ENV=dev")
    db = connect_database(settings)
    try:
        db.install()
        total, absent = build_graph(db)
        hidden = db.rows("""select s.name as subject, r.type, o.name as object, d.reserved from relations r
                            join entities s on s.id = r.subject_id join entities o on o.id = r.object_id
                            join documents d on d.id = r.document_id
                            where not exists (select 1 from chunk_locations l join chunks c on c.id = l.chunk_id
                                where l.version_id = d.current_version_id and l.page = r.page
                                and position(r.quote in regexp_replace(c.text, '[\\s\u00a0\u202f]+', ' ', 'g')) > 0)
                            order by r.id""")
        print(f"{total} relations, {db.row('select count(*) as n from entities')['n']} entités")
        for r in hidden:
            print(f"masquée : {r['subject']} {r['type']} {r['object']}"
                  f" ({'document réservé' if r['reserved'] else 'citation introuvable dans la version active'})")
        for o in absent:
            print(f"ignorée : {o['subject']} {o['type']} {o['object']} (document absent du corpus)")
    finally:
        db.close()


if __name__ == "__main__":
    main()
