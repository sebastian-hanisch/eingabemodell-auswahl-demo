"""PDF der Primäransicht (ein Datensatz), mit fpdf2 und den Kernschriften. Zeichen außerhalb von Latin-1 werden ersetzt."""

from fpdf import FPDF

from ema_format import zahl

ERSATZ = {"δ": "delta", "λ": "lambda", "μ": "mu", "–": "-", "—": "-", "„": '"', "“": '"', "”": '"', "‚": "'", "‘": "'", "’": "'",
          "€": "EUR", "≤": "<=", "≥": ">=", "→": "->", "…": "...", "·": "*", "−": "-"}


def latin1(text: str) -> str:
    for alt, neu in ERSATZ.items():
        text = text.replace(alt, neu)
    return text.encode("latin-1", "replace").decode("latin-1")


def erstelle_pdf(titel: str, einstellungen, kopf, zeilen, saetze) -> bytes:
    """einstellungen: [(Name, Wert)]; kopf: Spaltenüberschriften; zeilen: Liste von Textzeilen der Tabelle; saetze: Sätze darunter."""
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 9, latin1(titel), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for name, wert in einstellungen:
        pdf.cell(0, 6, latin1(f"{name}: {wert}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    breiten = (40, 40, 50, 40)
    pdf.set_font("Helvetica", "B", 9)
    for b, t in zip(breiten, kopf):
        pdf.cell(b, 6, latin1(t), border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 9)
    for zeile in zeilen:
        for b, t in zip(breiten, zeile):
            pdf.cell(b, 5.5, latin1(t), border=1)
        pdf.ln()
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 10)
    for satz in saetze:
        pdf.multi_cell(0, 5.5, latin1(satz.replace("**", "")), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)
    return bytes(pdf.output())


def tabelle(namen, wahr, modell, wahl):
    return [(n + (" (Wahl)" if i == wahl else ""), zahl(wahr[i]), zahl(modell[i]), zahl(wahr[i] - min(wahr))) for i, n in enumerate(namen)]
