"""Builds two small synthetic annual reports (fictional companies) with reportlab.

They reproduce what makes real reports hard: running footers on every page,
numbered section headings, and financial tables next to prose.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pytest
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

FILLER = ("Le Groupe poursuit sa stratégie de développement dans ses marchés historiques "
          "et maintient une politique financière prudente. ") * 3

REPORTS = {
    "alpha_2024": ("Alpha Industries", 2024, [
        ("1. Message du Président", "L'exercice 2024 a été marqué par une croissance organique de 4,2 %. " + FILLER),
        ("2. Gestion des risques", "Le principal risque de liquidité concerne le refinancement de l'emprunt "
                                   "obligataire arrivant à échéance en mars 2026. " + FILLER),
        ("3. Endettement financier", "La dette financière nette s'établit à 2 341 M€ au 31 décembre 2024, "
                                     "contre 2 102 M€ un an plus tôt. Le levier atteint 2,1x l'EBITDA. " + FILLER),
        ("4. Comptes consolidés", "TABLE"),
        ("5. Gouvernance", "Le conseil d'administration compte douze membres dont sept indépendants. " + FILLER),
        ("6. Perspectives", "Le Groupe vise une marge opérationnelle supérieure à 11 % en 2025. " + FILLER),
    ]),
    "boreal_2024": ("Boreal Retail", 2024, [
        ("1. Profil", "Boreal Retail exploite 412 magasins en Europe du Nord. " + FILLER),
        ("2. Activité", "Le chiffre d'affaires atteint 5 870 M€, en hausse de 1,8 %. " + FILLER),
        ("3. Covenants bancaires", "Le contrat de crédit renouvelable impose un ratio de levier inférieur à "
                                   "3,5x, respecté au 31 décembre 2024 avec 2,9x. " + FILLER),
        ("4. Ressources humaines", "L'effectif total est de 18 300 collaborateurs. " + FILLER),
        ("5. Environnement", "Les émissions de scope 1 et 2 ont baissé de 12 %. " + FILLER),
        ("6. Perspectives", "Boreal prévoit l'ouverture de 25 magasins en 2025. " + FILLER),
    ]),
}


def _footer(name):
    def draw(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.drawString(40, 25, f"{name} - Document d'enregistrement universel 2024")
        canvas.drawRightString(555, 25, str(doc.page))
    return draw


def make_pdf(path: Path, company: str, sections) -> None:
    st = getSampleStyleSheet()
    story = []
    for title, body in sections:
        story.append(Paragraph(title, st["Heading2"]))
        if body == "TABLE":
            intro = "Les principaux agrégats du bilan consolidé sont présentés ci-dessous."
            story.append(Paragraph(intro, st["Normal"]))
            data = [["En M€", "2024", "2023"], ["Chiffre d'affaires", "9 812", "9 415"],
                    ["EBITDA", "1 115", "1 064"], ["Dette financière nette", "2 341", "2 102"],
                    ["Capitaux propres", "4 980", "4 731"]]
            t = Table(data)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))
            story.append(t)
        else:
            story.append(Paragraph(body, st["Normal"]))
        story.append(Spacer(1, 12))
        story.append(PageBreak())
    SimpleDocTemplate(str(path), pagesize=A4).build(story, onFirstPage=_footer(company), onLaterPages=_footer(company))


@pytest.fixture(scope="session")
def corpus(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("data")
    raw = root / "raw"
    raw.mkdir()
    rows = []
    for doc_id, (company, year, sections) in REPORTS.items():
        make_pdf(raw / f"{doc_id}.pdf", company, sections)
        groups = "public" if doc_id == "alpha_2024" else "analysts"
        rows.append({"file": f"{doc_id}.pdf", "company": company, "year": year, "doc_type": "annual_report",
                     "groups": groups, "url": ""})
    with open(root / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return root
