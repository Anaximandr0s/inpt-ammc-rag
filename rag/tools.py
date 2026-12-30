"""Les outils de l'assistant : des fonctions Python ordinaires, et leur description pour le modèle.

Ajouter un outil = 1) écrire une fonction, 2) la décrire dans TOOLS, 3) l'ajouter à FUNCTIONS.

Chaque fonction reçoit ctx, préparé par agent.py : ctx.db, ctx.retriever, ctx.filters (filtres de la page),
ctx.mode, ctx.rerank et ctx.sources (sources de la réponse ; le numéro cité est la position dans la liste)."""
from datetime import date, datetime
from rag.calculation import compute
from rag.catalogue import name_key
from rag.generation import describe
from rag.graph import find_entity, walk
from rag.retrieval import build_filters, matches, to_hit

SCOPE = ("Publications du corpus consultable (au moins un document actif), hors récapitulatifs de l'AMMC. "
         "Les états financiers n'ont pas de date de publication : un filtre de dates les exclut.")

# Une ligne par publication, même si elle a plusieurs PDF. Un document peut être lié à sa publication
# directement ou par la table publication_documents : « union » réunit les deux liens sans doublon.
PUBLICATIONS = """
select p.id, p.title, p.category, p.url, p.published_at, p.reporting_year, array_agg(distinct d.id) as document_ids
from publications p
join (select publication_id, document_id from publication_documents
      union select publication_id, id from documents) link on link.publication_id = p.id
join documents d on d.id = link.document_id
where d.current_version_id is not null and not d.reserved and d.withdrawn_at is null and not p.is_digest
  and (%(issuers)s::int[] is null or exists (select 1 from publication_issuers pi
       where pi.publication_id = p.id and pi.issuer_id = any(%(issuers)s)))
  and (%(categories)s::text[] is null or p.category = any(%(categories)s))
  and (%(date_from)s::date is null or p.published_at >= %(date_from)s)
  and (%(date_to)s::date is null or p.published_at <= %(date_to)s)
  and (%(years)s::int[] is null or p.reporting_year = any(%(years)s))
group by p.id"""


def find_company(db, name):
    """« label vie » → identifiant de Label'Vie. Société inconnue : erreur, jamais tout le corpus."""
    rows, key = db.rows("select id, name, aliases from issuers order by name"), name_key(name)
    exact = [r for r in rows if key in [name_key(n) for n in (r["name"], *r["aliases"])]]
    found = exact or [r for r in rows if key and name_key(r["name"]).startswith(key)]
    if len(found) != 1:
        raise ValueError(f"Société inconnue ou ambiguë : {name}. Disponibles : {', '.join(r['name'] for r in rows)}")
    return found[0]["id"]


def combine_filters(ctx, companies=None, date_from=None, date_to=None, reporting_year=None):
    """Filtres du modèle ET filtres de la page : le modèle peut restreindre la page, jamais l'élargir."""
    asked = {"issuers": [find_company(ctx.db, name) for name in companies or []],
             "categories": [],               # le type se choisit dans la page
             "years": [int(reporting_year)] if reporting_year else []}
    filters = {}
    for field, values in asked.items():
        allowed = ctx.filters.get(field)
        if allowed and not set(values) <= set(allowed):
            raise ValueError("Demande hors des filtres choisis par l'utilisateur dans la page.")
        filters[field] = values or allowed or None
    starts = [ctx.filters.get("date_from"), date.fromisoformat(date_from) if date_from else None]
    ends = [ctx.filters.get("date_to"), date.fromisoformat(date_to) if date_to else None]
    filters["date_from"] = max((d for d in starts if d), default=None)
    filters["date_to"] = min((d for d in ends if d), default=None)
    if filters["date_from"] and filters["date_to"] and filters["date_from"] > filters["date_to"]:
        raise ValueError("Période vide, ou hors des filtres choisis par l'utilisateur dans la page.")
    return filters


def add_catalogue_source(ctx, filters, total, publications=()):
    """Un résultat SQL est une source comme une autre, mais sans page ni score."""
    names = ctx.db.rows("select name from issuers where id = any(%s) order by name", (filters["issuers"] or [],))
    used = {"sociétés": [r["name"] for r in names], "types": filters["categories"], "exercices": filters["years"],
            "du": filters["date_from"], "au": filters["date_to"]}
    used = {label: value for label, value in used.items() if value}
    ctx.sources.append({"kind": "catalogue", "total": total, "filters": used,
                        "publications": publications, "at": datetime.now()})
    return {"source": len(ctx.sources), "total": total, "filters": used, "scope": SCOPE}


def count_publications(ctx, companies=None, date_from=None, date_to=None, reporting_year=None):
    filters = combine_filters(ctx, companies, date_from, date_to, reporting_year)
    rows = ctx.db.rows(f"select category, count(*) as n from ({PUBLICATIONS}) found group by category order by n desc", filters)
    result = add_catalogue_source(ctx, filters, sum(r["n"] for r in rows))
    return {**result, "by_category": {r["category"]: r["n"] for r in rows}}


def list_publications(ctx, companies=None, date_from=None, date_to=None, reporting_year=None, limit=5):
    """Publications de la plus récente à la plus ancienne. Même début que count_publications."""
    filters = combine_filters(ctx, companies, date_from, date_to, reporting_year)
    limit = min(max(int(limit or 5), 1), 10)
    # « total » compte toutes les publications trouvées, avant la limite.
    sql = f"select *, count(*) over () as total from ({PUBLICATIONS}) found " \
          f"order by published_at desc nulls last, id limit %(limit)s"
    rows = ctx.db.rows(sql, {**filters, "limit": limit})
    total = rows[0]["total"] if rows else 0
    result = add_catalogue_source(ctx, filters, total, rows)
    fields = ("title", "category", "published_at", "reporting_year", "document_ids")
    return {**result,
            "truncated": total > limit,
            "publications": [{k: row[k] for k in fields} for row in rows]}


def search_passages(ctx, query, company=None, document_ids=None, top_k=4):
    # Une seule société par recherche : pour comparer, le modèle doit chercher chacune séparément.
    try:
        chosen = combine_filters(ctx, [company] if company else None)
    except ValueError as error:
        raise ValueError(f"{error} Pour une société hors de cette liste, utiliser relations.") from None
    filters = build_filters(chosen["issuers"], chosen["categories"], chosen["date_from"], chosen["date_to"], chosen["years"])
    if document_ids:
        filters["document_id"] = {"$in": list(document_ids)}
    if company and company.lower() not in query.lower():
        query = f"{company} {query}"         # sans le nom de la société, la recherche dense vise moins bien
    hits = ctx.retriever.retrieve(query, min(max(int(top_k or 4), 1), 6), ctx.mode, filters, rerank=ctx.rerank)
    passages = []
    for hit in hits:
        if not matches(hit, filters):        # l'index propose, PostgreSQL a le dernier mot
            continue
        known = [s.get("chunk_id") for s in ctx.sources]
        if hit["chunk_id"] not in known:     # un passage retrouvé deux fois garde son numéro
            ctx.sources.append({"kind": "passage", **hit})
            known.append(hit["chunk_id"])
        passages.append({"source": known.index(hit["chunk_id"]) + 1, "about": describe(hit),
                         "document_id": hit["doc_id"], "text": hit["text"]})
    return {"passages": passages}


# L'étape est dans le verbe et rappelée dans « warning » : sinon le modèle présente une annonce comme une opération réalisée.
VERBS = {("acquiert", "announced"): "a annoncé l'acquisition, non confirmée ici, de", ("acquiert", "completed"): "a acquis",
         ("cède", "announced"): "a annoncé la cession, non confirmée ici, de", ("cède", "completed"): "a cédé"}


def relations(ctx, entity):
    """Relations à un ou deux sauts. Une fiche AMMC ou un passage de PDF devient une source, comme ailleurs."""
    if not ctx.db.row("select to_regclass('relations') as found")["found"]:
        raise ValueError("Graphe non construit dans cet environnement. Utiliser search_passages.")
    start = find_entity(ctx.db, entity)
    rows = walk(ctx.db, start["id"], combine_filters(ctx))
    passages = {p["chunk_id"]: p for p in ctx.db.rows(
        "select * from active_passages where chunk_id = any(%s)", ([r["chunk_id"] for r in rows if r["chunk_id"]],))}
    issuers = {i["id"]: i for i in ctx.db.rows("select id, name, fetched_at from issuers")}
    found, pending = [], []
    done = {(r["subject_id"], r["type"], r["object_id"]) for r in rows if r["stage"] == "completed"}
    for row in rows:
        if row["stage"] == "announced" and (row["subject_id"], row["type"], row["object_id"]) in done:
            continue                         # la réalisation remplace l'annonce
        field, value = ("chunk_id", row["chunk_id"]) if row["chunk_id"] else ("profile_of", row["issuer_id"])
        known = [s.get(field) for s in ctx.sources]
        if value not in known:
            issuer = issuers.get(row["issuer_id"])
            ctx.sources.append({"kind": "passage", **to_hit(passages[value], None)} if row["chunk_id"] else
                               {"kind": "profile", "profile_of": value, "issuer": issuer["name"], "at": issuer["fetched_at"], "text": ""})
            known.append(value)
        line = {"relation": f"{row['subject']} {VERBS.get((row['type'], row['stage']), row['type'])} {row['object']}", "detail": row["detail"],
                "date": row["dated"], "source": known.index(value) + 1}
        found.append({k: v for k, v in line.items() if v is not None})
        if not row["chunk_id"]:              # texte de la fiche, pour vérifier les pourcentages cités
            ctx.sources[line["source"] - 1]["text"] += f"{line['relation']} : {row['detail'] or ''}\n"
        if row["stage"] == "announced" and row["hop"] == 1:
            pending.append(f"{line['relation']} ({row['dated']:%d/%m/%Y})" if row["dated"] else line["relation"])
    warning = {"warning": "À préciser dans la réponse : opération seulement annoncée, réalisation non confirmée dans le "
                          "corpus. " + " ; ".join(pending)} if pending else {}
    return {"start": start["name"], **warning, "relations": found,
            "reading": "« dirige » = dirigeant ; « administre » = membre du conseil, à ne pas présenter comme dirigeant. "
                       "Reprendre noms et fonctions tels quels. Citer entre crochets le numéro « source » du lien utilisé."}


def calculate(ctx, operation, label, first, second):
    """Le résultat devient une source : il se cite, et son chiffre est vérifié comme les autres."""
    done = compute(operation, first, second, ctx.sources)
    used = sorted({int(first["source"]), int(second["source"])})
    ctx.sources.append({"kind": "calculation", "label": label, **done, "inputs": used,
                        "text": f"{done['formula']} = {done['result']}"})
    return {"source": len(ctx.sources), **done, "inputs": used}


# Ce que notre code accepte d'exécuter.
FUNCTIONS = {
    "count_publications": count_publications,
    "list_publications": list_publications,
    "search_passages": search_passages,
    "relations": relations,
    "calculate": calculate,
}

# Ce que le modèle voit : un nom, une description, des paramètres (JSON Schema). Jamais le code.
# Peu de paramètres : à l'essai, le modèle ajoutait des filtres non demandés et ratait des documents.
def tool(name, description, required=(), **parameters):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": parameters, "required": list(required)}}}


CATALOGUE_FILTERS = {
    "companies": {"type": "array", "items": {"type": "string"}, "description": "Noms des sociétés"},
    "date_from": {"type": "string", "description": "Publié à partir du, AAAA-MM-JJ"},
    "date_to": {"type": "string", "description": "Publié jusqu'au, AAAA-MM-JJ"},
    "reporting_year": {"type": "integer", "description": "Exercice des états financiers uniquement. "
                                                         "Pour « publié en 2026 », utiliser les dates."}}

VALUE = {"type": "object", "required": ["value", "unit", "period", "source"], "properties": {
    "value": {"type": "string", "description": "Nombre tel qu'écrit dans la source : « 1 442 », « -109 »"},
    "unit": {"type": "string", "description": "Unité avec son échelle : « MDH », « millions USD », « % »"},
    "period": {"type": "string", "description": "« 2025 », « S1 2025 », « T3 2025 » ou « 30/06/2025 »"},
    "source": {"type": "integer", "description": "Numéro de la source où figure ce nombre"}}}

TOOLS = [
    tool("count_publications", "Compte les publications du corpus, au total et par type. Ne donne ni montant, ni "
                               "effectif, ni aucun chiffre écrit dans un document : pour cela, search_passages.",
         **CATALOGUE_FILTERS),
    tool("list_publications", "Liste les publications les plus récentes d'une société : titre, date, type, exercice. "
                              "Pour « quelles sont les publications », « les dernières ». Ne compte pas : count_publications.",
         **CATALOGUE_FILTERS,
         limit={"type": "integer", "description": "Nombre de publications à renvoyer, 1 à 10, 5 par défaut"}),
    tool("search_passages", "Cherche des extraits de PDF. Pour un chiffre, un fait, une explication. "
                            "Pour comparer deux sociétés, faire deux recherches.",
         required=["query"],
         query={"type": "string", "description": "Ce qu'on cherche, avec la société et la période"},
         company={"type": "string", "description": "Nom d'une seule société"},
         document_ids={"type": "array", "items": {"type": "string"}, "description": "Chercher dans ces documents seulement"},
         top_k={"type": "integer", "description": "1 à 6, 4 par défaut"}),
    tool("relations", "Liens entre sociétés, personnes et opérations : qui dirige, administre, détient, acquiert ou cède. "
                      "Suit deux liens d'un coup : société achetée, puis acheteur, puis dirigeants de l'acheteur. "
                      "À utiliser en premier pour « dirigeants de la société qui a acquis X » ou « même actionnaire que X ».",
         required=["entity"],
         entity={"type": "string", "description": "Une seule société, personne ou mine : le nom connu dans la question"}),
    tool("calculate", "Calcule une évolution en %, un écart ou une part à partir de deux chiffres déjà trouvés par "
                      "search_passages. Refuse des unités ou périodes différentes. À appeler après la recherche.",
         required=["operation", "label", "first", "second"],
         operation={"type": "string", "enum": ["evolution", "ecart", "part"],
                    "description": "evolution : de first (ancien) à second (récent), en %. ecart : second moins first. "
                                   "part : first divisé par second, en %"},
         label={"type": "string", "description": "Ce qui est calculé : « chiffre d'affaires de Managem »"},
         first=VALUE, second=VALUE)]
