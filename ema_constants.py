"""Reglergrenzen, Voreinstellungen, Presets, Farben."""

M_WERTE = (50, 100, 200, 500, 1000, 2000)
DELTA_WERTE = (2, 5)
DEFAULT_M, DEFAULT_DELTA = 500, 2
SEED_MAX = 999_999
DEFAULT_SEED = 1

# Experiment 1: Verfahren mit endlich vielen Läufen. Kennung -> (Art, Wert)
VERFAHREN = {"g10": ("fest", 10), "g20": ("fest", 20), "g50": ("fest", 50), "g100": ("fest", 100), "g200": ("fest", 200),
             "g500": ("fest", 500), "g1000": ("fest", 1000), "kn5": ("kn", 5), "kn2": ("kn", 2)}
VERFAHREN_WAHL = tuple(VERFAHREN)
DEFAULT_E1_VERFAHREN = "g1000"
KN_N0 = 20

# Experiment 2 (nur vorgerechnete Zellen)
E2_M_WERTE = (100, 500)
E2_VERFAHREN = ("g10", "g100", "g1000", "kn5", "kn2")
DEFAULT_E2_M, DEFAULT_E2_VERFAHREN = 500, "g1000"

# Experiment 3
E3_QUELLEN = (0, 1, 2, 3)
DEFAULT_E3_QUELLE = 3
E3_SHIFT_MIN, E3_SHIFT_MAX, DEFAULT_E3_SHIFT = -25, 25, -5

# Experiment 4
E4_REGELN = ("haeufigste_beste", "median", "quantil95")
DEFAULT_E4_REGEL = "median"
REGEL_NAMEN = {"eingesetzt": "eingesetzte Schätzwerte", "haeufigste_beste": "häufigste Beste im Posterior", "median": "kleinster Median",
               "quantil95": "kleinstes 95-%-Quantil"}
REGEL_TEXTE = {
    "eingesetzt": "Die Schätzwerte werden eingesetzt, als wären sie wahr; gewählt wird die dort billigste Verteilung (Vergleichsmaß aller anderen).",
    "haeufigste_beste": "1 000 Ratensätze aus dem Posterior ziehen und die Verteilung wählen, die in den meisten davon die billigste ist.",
    "median": "1 000 Ratensätze aus dem Posterior ziehen und je Verteilung den Median der Kosten bilden; gewählt wird der kleinste.",
    "quantil95": "Gewählt wird die Verteilung mit dem kleinsten 95-%-Quantil der Kosten über die Posterior-Ziehungen. Das ist ein anderes Ziel (Vorsicht gegen teure "
                 "Fälle) und nicht das Verfahren von Fan, Hong und Zhang.",
}

# Experiment 5 (zweites Beispiel)
E5_H_WERTE = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
E5_ABSTAENDE = (0.02, 0.05, 0.1, 0.2)
E5_LAGEN = ("ungünstig", "gestreut")
DEFAULT_E5_H, DEFAULT_E5_ABSTAND, DEFAULT_E5_M, DEFAULT_E5_LAGE = 0.5, 0.05, 500, "ungünstig"
E5_INSTANZEN, E5_DATENSAETZE = 400, 2000
E5_INSTANZ_MIN, E5_INSTANZ_MAX, DEFAULT_E5_INSTANZ = 1, 400, 1

# Schwellen der Verdikte
MARKE_KAUM = 0.99            # ab dieser Quote bzw. diesem Median: „stört kaum“
SE_FAKTOR = 3.0              # Unterschied gesichert ab 3 Standardfehlern
HILFT_PUNKTE = 5.0           # „hilft“ ab 5 Punkten Gewinn
KAUM_ZU_GEWINNEN_PUNKTE = 10.0   # höchstmöglicher Gewinn darunter: „kaum etwas zu gewinnen“

PRESETS = {
    "Wenig Daten (m = 50)": {"m": 50, "e1_verfahren": "g100"},
    "Standard (m = 500)": {},
    "Viele Daten (m = 2 000)": {"m": 2000},
    "Weites Ziel (PGS(5))": {"delta": 5},
    "Nullprobe (Auftragsmix)": {"e5_h": 0.0},
}
STANDARD_PRESET = "Standard (m = 500)"
PRESET_HELP = {
    "Wenig Daten (m = 50)": "50 Beobachtungen je Quelle. Experiment 1 zeigt die Grenze; endlich viele Läufe sind für m = 50 nicht vorgerechnet, nur der Einzellauf läuft live.",
    "Standard (m = 500)": "500 Beobachtungen je Quelle, Ziel PGS(2), 1 000 Läufe je Verteilung. Das ist die Voreinstellung.",
    "Viele Daten (m = 2 000)": "2 000 Beobachtungen je Quelle: Wie weit rückt die Grenze nach oben?",
    "Weites Ziel (PGS(5))": "Statt weniger als 2 zählt jetzt jede Wahl, die weniger als 5 teurer ist als die beste.",
    "Nullprobe (Auftragsmix)": "Stellt Experiment 5 auf h = 0: Alle Varianten haben denselben Auftragsmix und reagieren gleich auf den Schätzfehler.",
}

FARBE_WAHR = "#6c757d"
FARBE_MODELL = "#1f77b4"
FARBE_WAHL = "#d62728"
FARBE_BESTE = "#2ca02c"
FARBE_GRENZE = "#9467bd"
FARBE_KN = "#ff7f0e"
