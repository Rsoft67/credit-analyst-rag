"""Spot questions about a company that is not in the corpus.

A reranker scores topical relevance: for "net debt of Kering", a page about the net debt of
another group scores high. Comparing names is the only reliable way to catch that case, so the
question is checked against the companies of the index and a list of large listed groups.

The check is conservative: it refuses only when an absent company is named and no available one
is, so "How exposed is Forvia to Stellantis?" still goes through. Companies outside the list
(and outside the index) are not detected.
"""
from __future__ import annotations

import re

from .bm25 import normalize

# Mostly CAC 40 / SBF 120 groups, plus a few other large issuers.
KNOWN_COMPANIES = (
    "Accor", "Air France-KLM", "Air Liquide", "Airbus", "Alstom", "Alten", "Amundi", "ArcelorMittal", "Arkema",
    "Atos", "Axa", "BIC", "bioMérieux", "BNP Paribas", "Bolloré", "Bouygues", "Bureau Veritas", "Capgemini",
    "Carrefour", "Casino", "Clariane", "Coface", "Covivio", "Crédit Agricole", "Danone", "Dassault Aviation",
    "Dassault Systèmes", "Derichebourg", "Edenred", "EDF", "Eiffage", "Elior", "Elis", "Emeis", "Engie", "Eramet",
    "EssilorLuxottica", "Eurazeo", "Eurofins", "Euronext", "Eutelsat", "Fnac Darty", "Forvia", "Gecina", "Getlink",
    "Hermès", "Icade", "Iliad", "Imerys", "Ipsen", "Ipsos", "JCDecaux", "Kering", "Klépierre", "Korian", "L'Oréal",
    "Lagardère", "Legrand", "LVMH", "Mercialys", "Michelin", "Natixis", "Nexans", "Nexity", "Nokia", "Orange",
    "Orpea", "OVHcloud", "Pernod Ricard", "Pluxee", "Publicis", "Rémy Cointreau", "Renault", "Rexel", "Rubis",
    "Safran", "Saint-Gobain", "Sanofi", "Sartorius", "Schneider Electric", "SCOR", "Groupe SEB", "SNCF",
    "Société Générale", "Sodexo", "Soitec", "Solvay", "Sopra Steria", "Spie", "Stellantis", "STMicroelectronics",
    "Suez", "Technip Energies", "Teleperformance", "Thales", "TotalEnergies", "Ubisoft", "Unibail-Rodamco-Westfield",
    "Valeo", "Vallourec", "Veolia", "Verallia", "Vicat", "Vinci", "Virbac", "Vivendi", "Wendel", "Worldline",
)
# Also everyday French words: matched only when capitalised.
COMMON_WORDS = {"orange", "casino", "rubis", "safran"}
GENERIC = {"groupe", "group", "sa", "se"}


def _key(text: str) -> str:
    return " ".join(w for w in re.split(r"[\W_]+", normalize(text)) if w and w not in GENERIC)


def _aliases(company: str) -> set[str]:
    """Full name, plus the first word when it is distinctive ("Casino" for "Casino Guichard-Perrachon")."""
    key = _key(company)
    first = key.split(" ")[0]
    return {key, first} if len(first) > 4 else {key}


def _named(question: str, alias: str) -> bool:
    if alias in COMMON_WORDS:
        return re.search(rf"\b({alias.capitalize()}|{alias.upper()})\b", question) is not None
    return bool(alias) and f" {alias} " in f" {_key(question)} "


def absent_company(question: str, available: set[str], indexed: set[str] = frozenset()) -> str | None:
    """Name of the company the question is about if it is not in `available`, else None.

    `indexed` holds every company of the index, including those hidden from the user: they are
    treated like absent ones, so the refusal does not reveal that a restricted document exists.
    """
    if any(_named(question, a) for c in available for a in _aliases(c)):
        return None
    for name in (*sorted(indexed), *KNOWN_COMPANIES):
        aliases = _aliases(name) if name in indexed else {_key(name)}
        if any(_named(question, a) for a in aliases):
            return name
    return None
