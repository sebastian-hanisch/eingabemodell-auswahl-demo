"""Verdikte an von Hand gesetzten Werten: je erreichbarem Zweig eine Aussage, dazu die Schwellen und jede Zahl im Text."""

import numpy as np

import ema_ergebnisse as E
import ema_evaluation as ev
import ema_family as F


def _q(wert, anzahl=1000):
    return E.Quote(wert, anzahl)


def _punkt(quote, grenze, laeufe=150.0, se=0.002, anzahl=1000, art="fest", wert=10):
    return E.EchtErgebnis(art, wert, _q(quote, anzahl), _q(grenze, anzahl), quote - grenze, se, laeufe)


def test_datensatz_beste():
    art, text = ev.verdict_datensatz("(3,3,4)", True, 0.0, 0.0, 2)
    assert art == "success" and "wahr beste" in text and "(3,3,4)" in text and "richtig oder falsch" in text


def test_datensatz_gute_aber_nicht_beste_und_schwelle_streng():
    art, text = ev.verdict_datensatz("(2,4,4)", False, 0.111, 0.14, 2)
    assert art == "info" and "0,111" in text and "weniger als δ = 2" in text
    assert ev.verdict_datensatz("x", False, 2.0, 2.5, 2)[0] == "warning"           # genau δ ist nicht gut
    assert ev.verdict_datensatz("x", False, 1.999, 2.5, 2)[0] == "info"


def test_datensatz_teure_wahl_nennt_prozent():
    art, text = ev.verdict_datensatz("(2,3,5)", False, 3.231, 4.01, 2)
    assert art == "warning" and "3,23" in text and "4,0 % mehr" in text


def test_grenze_schwelle_099_ist_einschliesslich():
    art, text = ev.verdict_grenze(500, 2, 0.99)
    assert art == "success" and "kaum" in text and "PGS(2)" in text and "99,0 %" in text and "500 Beobachtungen" in text
    art, text = ev.verdict_grenze(100, 2, 0.9899)
    assert art == "info" and "kaum" not in text and "nur Parameterfehler" in text


def test_endlich_nicht_gemessen():
    assert ev.verdict_endlich("x", None, []) == ("info", "Mit endlich vielen Läufen hier nicht gemessen.")


def test_endlich_naeher_heran():
    reihe = [_punkt(0.77, 0.93, 150), _punkt(0.91, 0.93, 15000)]
    art, text = ev.verdict_endlich("gleich verteilt", reihe[1], reihe)
    assert art == "info" and "91,0 %" in text and "93,0 %" in text and "näher an der Grenze derselben Datensätze als beim kleinsten" in text
    assert "kein gemessener Punkt lag darüber" in text and "Nicht jeder Schritt" not in text and "gemeinsamen" not in text


def test_endlich_ueber_der_grenze_nennt_differenz_und_standardfehler():
    p = _punkt(0.94, 0.93, se=0.004)
    art, text = ev.verdict_endlich("KN", p, [p])
    assert art == "warning" and "über der Grenze" in text and "+1,0 Punkte ± 0,4" in text and "lag darüber" not in text


def test_endlich_anderer_punkt_der_reihe_liegt_darueber():
    a, b = _punkt(0.94, 0.93, 150), _punkt(0.91, 0.93, 15000)
    art, text = ev.verdict_endlich("gleich verteilt", b, [a, b])
    assert art == "warning" and "Ein anderer Punkt derselben Reihe" in text and "+1,0 Punkte" in text


def test_endlich_ohne_annaeherung():
    reihe = [_punkt(0.92, 0.93, 150), _punkt(0.91, 0.93, 15000)]
    art, text = ev.verdict_endlich("gleich verteilt", reihe[1], reihe)
    assert art == "info" and "liegt hier nicht näher an der Grenze derselben Datensätze als der kleinste" in text


def test_endlich_alle_punkte_genau_an_der_grenze():
    reihe = [_punkt(1.0, 1.0, 150), _punkt(1.0, 1.0, 15000)]
    art, text = ev.verdict_endlich("KN", reihe[1], reihe)
    assert art == "info" and "genau an der Grenze" in text and "näher" not in text


def test_endlich_gleich_der_grenze_ist_nicht_darueber():
    reihe = [_punkt(0.90, 0.93, 150), _punkt(0.93, 0.93, 15000)]
    art, text = ev.verdict_endlich("gleich verteilt", reihe[1], reihe)
    assert art == "info" and "kein gemessener Punkt lag darüber" in text


def test_endlich_nicht_monoton_und_unterschied_der_reihenenden():
    reihe = [_punkt(0.77, 0.93, 150), _punkt(0.915, 0.93, 3000), _punkt(0.91, 0.93, 15000)]
    text = ev.verdict_endlich("gleich verteilt", reihe[2], reihe)[1]
    assert "Nicht jeder Schritt zu mehr Läufen brachte sie näher heran." in text
    gesichert = E.Reihenschritt(0.15, 0.0146, 1000)
    text = ev.verdict_endlich("gleich verteilt", reihe[2], reihe, gesichert)[1]
    assert "+15,0 Punkte ± 1,5 auf den 1 000 gemeinsamen Datensätzen, gesichert" in text and "**nicht**" not in text
    for schritt in (E.Reihenschritt(0.006, 0.0079, 1000), E.Reihenschritt(0.0, 0.0014, 1000), E.Reihenschritt(-0.01, 0.001, 1000)):
        text = ev.verdict_endlich("KN", reihe[2], reihe, schritt)[1]
        assert "**nicht** gesichert" in text
    # genau drei Standardfehler zählen als gesichert
    assert "**nicht**" not in ev.verdict_endlich("KN", reihe[2], reihe, E.Reihenschritt(0.03, 0.01, 1000))[1]
    # liegt ein Punkt darüber, bleibt es beim Hinweis darauf
    oben = [_punkt(0.94, 0.93, 150), _punkt(0.91, 0.93, 15000)]
    assert "gemeinsamen" not in ev.verdict_endlich("KN", oben[1], oben, gesichert)[1]


def _mk(anteile_je, weit, anzahl=4000):
    namen = ("(3,3,4)", "(2,4,4)", "(2,3,5)", "(3,4,3)")
    extra = (0.0, 0.111, 3.231, 29.723)
    return E.Mehrkosten(tuple(zip(namen, extra, anteile_je)), 0.2, 0.3, 0.05, weit, 29.723, anzahl)


def test_satz_mehrkosten_mit_und_ohne_teure_wahl():
    text = ev.satz_mehrkosten(_mk((0.394, 0.359, 0.213, 0.034), 0.034), 80.488)
    assert text.startswith("Das Mittel allein täuscht: 39 % der Datensätze wählen die beste und zahlen nichts")
    assert "3,40 % wählen eine Verteilung, die mindestens 29,72 (36,9 %) teurer ist." in text
    text = ev.satz_mehrkosten(_mk((0.493, 0.451, 0.056, 0.0), 0.0), 80.488)
    assert "täuscht" not in text and "0,00 %" not in text and "keiner der 4 000 Datensätze wählt eine Verteilung, die mindestens 29,72" in text
    assert "5,6 % wählen die drittbeste (2,3,5) und zahlen je Schicht 3,23 mehr." in text
    text = ev.satz_mehrkosten(_mk((0.6, 0.4, 0.0, 0.0), 0.0), 80.488)
    assert "Alle übrigen wählen die zweitbeste (2,4,4), die 0,111 teurer ist." in text


def _vgl(a, b, se=0.005, sicher=None, sg=None):
    return E.Modellvergleich(a, b, se, sicher, sg if sicher is not None else None, sg, 1000)


def test_modell_nicht_gemessen():
    assert ev.verdict_modell(None, 2) == ("info", "Diese Zelle ist nicht gemessen.")


def test_modell_drei_zweige_und_schwelle_drei_standardfehler():
    art, text = ev.verdict_modell(_vgl(0.996, 0.914), 2)
    assert art == "warning" and "99,6 %" in text and "nur in 91,4 %" in text and "Sicher" not in text
    art, text = ev.verdict_modell(_vgl(0.68, 0.73), 2)
    assert art == "info" and "schon im geschätzten Modell nur in 68,0 %" in text and "also mehr" in text
    assert "kein Unterschied gesichert" in ev.verdict_modell(_vgl(0.884, 0.880, se=0.0014), 2)[1]       # 0,004 < 3 · 0,0014
    assert "nur in" in ev.verdict_modell(_vgl(0.8845, 0.880, se=0.0014), 2)[1]                          # 0,0045 >= 0,0042
    assert "kein Unterschied gesichert" in ev.verdict_modell(_vgl(0.9, 0.9, se=0.0), 2)[1]             # exakt gleich


def test_modell_sicher_satz_nur_wenn_gemessen():
    text = ev.verdict_modell(_vgl(0.996, 0.914, sicher=0.33, sg=0.008), 5)[1]
    assert "„Sicher“ und wahr nicht weniger als 5 hinter der besten: 0,8 % aller Datensätze." in text


def test_sicher_pruefung_alle_zweige():
    assert ev.verdict_sicher(False, True, 0.0, 2)[0] == "info" and "nicht** „sicher“" in ev.verdict_sicher(False, True, 0.0, 2)[1]
    assert ev.verdict_sicher(True, True, 0.0, 2)[0] == "success"
    art, text = ev.verdict_sicher(True, False, 0.111, 2)
    assert art == "info" and "nicht die wahre beste" in text and "0,111" in text
    art, text = ev.verdict_sicher(True, False, 3.231, 2)
    assert art == "warning" and "3,23" in text
    assert ev.verdict_sicher(True, False, 2.0, 2)[0] == "warning"


NAMEN = ("λ", "Einfahrt", "Prüfung", "Laderampe")


def test_quellen_gesamtgrenze_hoch():
    art, text = ev.verdict_quellen(0.997, [1.0, 1.0, 1.0, 0.98], NAMEN, 2)
    assert art == "success" and "lohnt nicht" in text and "99,7 %" in text


def test_quellen_genau_eine_unter_der_marke():
    art, text = ev.verdict_quellen(0.93, [1.0, 1.0, 1.0, 0.94], NAMEN, 2)
    assert art == "info" and "Allein geschätzt senkt nur die Quelle **Laderampe**" in text and "94,0 %" in text and "99 %" in text
    assert "Mit allen vier geschätzten Raten sind es 93,0 %." in text and "keine Zerlegung der Lücke" in text
    assert "schlechter als alle vier" not in text and "weniger als halb so groß" not in text and "vor allem" not in text


def test_quellen_eine_allein_schlechter_als_alle_vier():
    art, text = ev.verdict_quellen(0.752, [1.0, 1.0, 1.0, 0.680], NAMEN, 2)
    assert art == "info" and "68,0 %" in text and "75,2 %" in text and "also schlechter als alle vier zusammen" in text
    assert "keine Zerlegung der Lücke" in text and "vor allem" not in text
    assert "schlechter als alle vier" not in ev.verdict_quellen(0.752, [1.0, 1.0, 1.0, 0.752], NAMEN, 2)[1]       # gleich ist nicht schlechter


def test_quellen_eine_unter_der_marke_erklaert_aber_wenig():
    art, text = ev.verdict_quellen(0.80, [1.0, 1.0, 1.0, 0.985], NAMEN, 2)
    assert "Ihr Abstand zu 100 % ist weniger als halb so groß wie der mit allen vier." in text and "keine Zerlegung" in text and "vor allem" not in text


def test_quellen_mehrere_und_keine():
    text = ev.verdict_quellen(0.8, [0.995, 0.97, 1.0, 0.9], NAMEN, 2)[1]
    assert "mehrere Quellen" in text and "Einfahrt 97,0 %" in text and "Laderampe 90,0 %" in text and "λ" not in text
    text = ev.verdict_quellen(0.97, [0.995, 0.999, 0.99, 0.991], NAMEN, 2)[1]
    assert "Keine Quelle allein erzeugt sie" in text          # genau 0,99 zählt nicht als darunter


def test_verschiebung_drei_zweige():
    art, text = ev.verdict_verschiebung("Rate Laderampe", 5, "(3,3,4)", True, 0.0, 2)
    assert art == "success" and "+5 %" in text
    art, text = ev.verdict_verschiebung("Rate Laderampe", -5, "(2,4,4)", False, 0.111, 2)
    assert art == "info" and "−5 %" in text and "zählt bei PGS(2) noch" in text
    art, text = ev.verdict_verschiebung("Rate Laderampe", -8, "(2,3,5)", False, 3.231, 2)
    assert art == "warning" and "nicht mehr" in text
    assert "um 0 %" in ev.verdict_verschiebung("x", 0, "(3,3,4)", True, 0.0, 2)[1]


def test_wirkung_reihenfolge_der_zweige():
    # hilft: mindestens 5 Punkte und mehr als 3 Standardfehler
    assert ev.verdict_regel("PCS", 5.0, 0.5, 0.5) == ("success", "Diese Regel hilft hier (PCS: +5,0 Punkte).")
    assert ev.verdict_regel("PCS", 4.9, 0.5, 0.5)[1] == "Diese Regel verschiebt wenig (PCS: +4,9 Punkte)."
    assert ev.verdict_regel("PCS", 6.0, 2.5, 0.5)[1].startswith("Diese Regel verschiebt wenig")              # nicht gesichert
    # schadet: Verlust über 3 Standardfehler, auch wenn kaum etwas zu gewinnen wäre
    assert ev.verdict_regel("PGS(5)", -1.0, 0.2, 0.999) == ("warning", "Diese Regel schadet hier (PGS(5): −1,0 Punkte).")
    assert ev.verdict_regel("PCS", -0.6, 0.2, 0.5)[1].startswith("Diese Regel verschiebt wenig")              # genau 3 SE: nicht
    # kaum etwas zu gewinnen: Rest unter 10 Punkten
    art, text = ev.verdict_regel("PGS(2)", 0.2, 0.1, 0.94)
    assert art == "info" and "höchstens +6,0 Punkte" in text and "gemessen: +0,2 Punkte" in text
    assert "verschiebt wenig" in ev.verdict_regel("PGS(2)", 0.2, 0.1, 0.90)[1]                              # Rest genau 10
    assert "0,0 Punkte" in ev.verdict_regel("PGS(5)", 0.0, 0.0, 1.0)[1]
    assert ev.verdict_zuteilung(-1.2, 0.1, 0.82)[1] == "Diese Zuteilregel schadet hier (PGS(2): −1,2 Punkte)."


def _zelle(pcs, spanne=(1.9, 2.9)):
    return F.Zelle(np.asarray(pcs, float), 0.0, spanne)


def test_familie_nullprobe_und_fehlerzweig():
    art, text = ev.verdict_familie(0.0, _zelle([1.0, 1.0]))
    assert art == "success" and "per Bauart" in text and "1,90" in text and "2,90" in text
    assert ev.verdict_familie(0.0, _zelle([1.0, 0.99]))[0] == "error"


def test_familie_kaum_und_sonst():
    art, text = ev.verdict_familie(0.1, _zelle([0.99] * 10))
    assert art == "success" and "stört das Eingabemodell kaum" in text
    pcs = np.linspace(0.3, 0.8, 11)
    art, text = ev.verdict_familie(0.5, _zelle(pcs))
    assert art == "info" and "Median der PCS 55,0 %" in text and "unter 35,0 %" in text
    assert ev.verdict_familie(0.5, _zelle([0.9899] * 3))[0] == "info"
