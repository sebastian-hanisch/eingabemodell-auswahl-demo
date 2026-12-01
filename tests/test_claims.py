"""Jede Zahl der README und der festen App-Texte wird hier aus den vorgerechneten Dateien bzw. live nachgerechnet.

Zahlen aus data/ema_daten.json sind festgeschriebene Messwerte (die Wahlen je Datensatz); geprüft wird, dass die README genau diese Auszählung nennt.
Zahlen des zweiten Beispiels werden live gerechnet und als Band geprüft. Kein Test hängt an einer Laufzeit."""

from pathlib import Path

import numpy as np
import pytest

import ema_ergebnisse as E
import ema_evaluation as ev
import ema_family as F
from ema_format import anteil, ganz, zahl

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")
M_ALLE = (50, 100, 200, 500, 1000, 2000)


def in_readme(text):
    assert text in README, text


def p(x, stellen=1):
    return zahl(100 * x, stellen)


def pkt(x):
    s = zahl(abs(x), 1)
    return ("+" if x > 0 and s != "0,0" else "−" if x < 0 and s != "0,0" else "") + s


def test_standardfehler_getrennt_fuer_pgs_und_pcs():
    assert max(E.grenz_quote(m, None).se for m in M_ALLE) > 0.007                        # die PCS braucht die eigene, höhere Angabe
    in_readme("Standardfehler bei PGS höchstens 0,7, bei der PCS höchstens 0,8 Punkte")


def test_grenze_ist_keine_schranke_fuer_jede_regel():
    """„kleinster Median“ liegt im Ersatzmodell über der Quote der eingesetzten Schätzwerte; der größte Gewinn in PGS(2) steht in der Kernaussage."""
    gewinne = {(m, r): E.regeln(m)[r]["pgs2"][1] for m in M_ALLE for r in ("haeufigste_beste", "median", "quantil95")}
    (m, regel), groesste = max(gewinne.items(), key=lambda t: t[1])
    assert (m, regel) == (50, "median") and groesste > 3 * E.regeln(50)["median"]["pgs2"][2]
    in_readme(f"kam in der Messung (Ersatzmodell) bis {zahl(groesste, 1)} Punkte darüber")
    for m, wort in ((50, "bei m = 50 um"), (100, "bei m = 100 um")):
        r = E.regeln(m)
        in_readme(f"{zahl(r['median']['pgs2'][1], 1)} Punkte (")
        assert f"{anteil(r['median']['pgs2'][0])[:-2]} statt {anteil(r['eingesetzt']['pgs2'][0])}" in " ".join(README.split()), (m, wort)
    assert "Wer die geschätzten Raten einsetzt, als wären sie wahr" in README and "Wer die Eingaberaten schätzt, kommt" not in README


def test_mehr_daten_am_staerksten_und_verschiedene_basis():
    for m, doppelt in ((100, 200), (500, 1000)):
        gewinn_daten = 100 * (E.grenz_quote(doppelt, 2).wert - E.grenz_quote(m, 2).wert)
        v = E.zuteilung(m)["varianten"]
        andere = [v[k]["pgs2"][1] for k in ("pilot", "orakel", "fest")] + [E.regeln(m)[r]["pgs2"][1] for r in ("haeufigste_beste", "median", "quantil95")]
        assert gewinn_daten > max(andere), m
    v = E.zuteilung(100)["varianten"]
    flach = " ".join(README.split())
    assert f"({p(v['gleich']['pgs2'][0])} → {anteil(v['fest']['pgs2'][0])})" in flach
    assert "verschiedene Basis" in flach and "auf 20 000 Datensätzen" in flach and "exakt auf je 4 000 Datensätzen" in flach


def test_wahre_kosten_und_abstaende():
    wahr = E.wahre_kosten()
    ordnung = np.argsort(wahr)
    assert [E.namen()[i] for i in ordnung[:4]] == ["(3,3,4)", "(2,4,4)", "(2,3,5)", "(3,4,3)"]
    d = wahr[ordnung[1:4]] - wahr[ordnung[0]]
    in_readme(f"beste Verteilung (3,3,4) mit {zahl(wahr[ordnung[0]], 3)}, dann (2,4,4) mit +{zahl(d[0], 3)}, (2,3,5) mit +{zahl(d[1], 3)} und (3,4,3) mit +{zahl(d[2], 3)}")
    in_readme("mindestens 29,72 (36,9 %)")
    assert zahl(E.mehrkosten(50).schwelle, 2) == "29,72" and p(E.mehrkosten(50).schwelle / wahr.min()) == "36,9"
    assert E.mehrkosten(50).schwelle == pytest.approx(d[2])


def test_pgs1_ist_pgs2():
    for m in M_ALLE:
        assert E.grenz_quote(m, 1).wert == E.grenz_quote(m, 2).wert


def test_grenztabelle():
    wahr_min = E.wahre_kosten().min()
    for m in M_ALLE:
        mk = E.mehrkosten(m)
        pcs, pgs2, pgs5 = (E.grenz_quote(m, d).wert for d in (None, 2, 5))
        zeile = (f"| {ganz(m)} | {anteil(pcs)} | {anteil(pgs2)} | {'100,0 %' if pgs5 > 0.9995 and m >= 500 else anteil(pgs5)} | "
                 f"{zahl(mk.mittel, 2)} ({zahl(mk.mittel_prozent, 2)} %) | {p(mk.anteil_weit, 2)} % |")
        in_readme(zeile)
        assert mk.mittel_prozent == pytest.approx(100 * mk.mittel / wahr_min)
        assert max(E.grenz_quote(m, 2).se, E.grenz_quote(m, 5).se) <= 0.007 and E.grenz_quote(m, None).se <= 0.008 and mk.se_prozent <= 0.12
    assert all(E.mehrkosten(m).anteil_weit == 0.0 for m in (500, 1000, 2000))
    assert int(round(E.mehrkosten(200).anteil_weit * 4000)) == 1
    assert E.grenz_quote(500, 5).wert == 1.0
    in_readme("bei m = 200 noch 1 von 4 000")
    in_readme("bei m = 500 in allen 4 000 Datensätzen erfüllt")
    in_readme("75,2 / 80,8 / 94,4 %")
    in_readme(f"{anteil(E.grenz_quote(50, None).wert)[:-2]} % (m = 50) bis {anteil(E.grenz_quote(2000, None).wert)}")
    in_readme("96,5 / 99,1 / 100,0 %")
    anteile = {name: a for name, _, a in E.mehrkosten(50).anteile}
    in_readme(f"wählen {p(anteile['(3,3,4)'])} % der Datensätze die beste, {p(anteile['(2,4,4)'])} % (2,4,4), {p(anteile['(2,3,5)'])} % (2,3,5) und {p(anteile['(3,4,3)'])} % (3,4,3)")
    in_readme(f"{zahl(E.mehrkosten(50).mittel, 2)} je Schicht ({zahl(E.mehrkosten(50).mittel_prozent, 2)} % der Bestkosten) bei m = 50 und {zahl(E.mehrkosten(500).mittel, 2)} ({zahl(E.mehrkosten(500).mittel_prozent, 2)} %)")


def _zelle(m, art, wert):
    r = E.echt(m, art, wert, 2)
    return f"{anteil(r.quote.wert)} ({anteil(r.grenze.wert)})"


def test_tabelle_der_echten_verfahren():
    for label, art, wert in (("gleich verteilt, 10 je Verteilung", "fest", 10), ("gleich verteilt, 100 je Verteilung", "fest", 100),
                             ("KN, δ_KN = 5", "kn", 5), ("KN, δ_KN = 2", "kn", 2)):
        in_readme(f"| {label} | {_zelle(100, art, wert)} | {_zelle(500, art, wert)} |")
    in_readme(f"| gleich verteilt, 1 000 je Verteilung | nicht gemessen | {_zelle(500, 'fest', 1000)} |")
    in_readme(f"10 → 1 000 Läufe je Verteilung {p(E.echt(500, 'fest', 10, 2).quote.wert)[:4]}")
    assert E.echt(100, "fest", 1000, 2) is None
    laeufe = {(m, d): E.echt(m, "kn", d, 2).laeufe for m in (100, 500) for d in (5, 2)}
    in_readme(f"KN im Mittel {ganz(laeufe[100, 5])} und {ganz(laeufe[500, 5])} Läufe (δ_KN = 5, m = 100 und 500) bzw. {ganz(laeufe[100, 2])} und {ganz(laeufe[500, 2])} (δ_KN = 2)")
    assert E.echt(100, "fest", 10, 2).quote.anzahl == 2000 and E.echt(500, "fest", 200, 2).quote.anzahl == 1000
    assert E.echt(500, "kn", 2, 2).quote.anzahl == 1000 and E.echt(500, "kn", 5, 2).quote.anzahl == 2000


def test_kernaussage_keine_zelle_ueber_der_grenze_und_groesster_aufwand_naeher():
    zellen = [(m, a, w) for m in (100, 500) for a, w in E.verfahren_schluessel(m)]
    assert len(zellen) == 15
    assert all(E.echt(m, a, w, 2).differenz <= 0 and E.echt(m, a, w, 5).differenz <= 0 for m, a, w in zellen)
    se_abstand = []
    for m in (100, 500):
        for art in ("fest", "kn"):
            reihe = sorted((E.echt(m, a, w, 2) for a, w in E.verfahren_schluessel(m) if a == art), key=lambda r: r.laeufe)
            assert -reihe[-1].differenz < -reihe[0].differenz, (m, art)
            se_abstand.append(-reihe[-1].differenz / reihe[-1].se_differenz)
    assert 2.35 < max(se_abstand) <= 2.45
    in_readme("höchstens 2,4 Standardfehler")
    ueber = [(m, a, w, E.echt(m, a, w, None)) for m, a, w in zellen if E.echt(m, a, w, None).differenz > 0]
    assert len(ueber) == 2
    werte = sorted(100 * r.differenz for *_, r in ueber)
    assert werte == pytest.approx([0.15, 0.30])
    assert all(round(r.differenz / r.se_differenz, 1) == 0.2 for *_, r in ueber)
    in_readme("2 der 15 Zellen knapp darüber (+0,15 und +0,30 Punkte, je 0,2 Standardfehler)")


def test_reihen_nicht_monoton_und_bei_kn_nicht_gesichert():
    nicht_monoton, gesichert = [], {}
    for m in (100, 500):
        for art in ("fest", "kn"):
            reihe = sorted((E.echt(m, a, w, 2) for a, w in E.verfahren_schluessel(m) if a == art), key=lambda r: r.laeufe)
            abstand = [-r.differenz for r in reihe]
            if any(b > a for a, b in zip(abstand, abstand[1:])):
                nicht_monoton.append((m, art))
            s = E.reihen_schritt(m, art, 2)
            assert s.anzahl == min(reihe[0].quote.anzahl, reihe[-1].quote.anzahl)
            gesichert[m, art] = s.gewinn >= 3 * s.se
            art_, text = ev.verdict_endlich("x", reihe[-1], reihe, s)
            assert art_ == "info" and "näher an der Grenze derselben Datensätze" in text
            assert ("Nicht jeder Schritt" in text) == ((m, art) in nicht_monoton)
            assert ("**nicht** gesichert" in text) == (art == "kn")
    assert nicht_monoton == [(500, "fest")]
    assert gesichert == {(100, "fest"): True, (100, "kn"): False, (500, "fest"): True, (500, "kn"): False}
    flach = " ".join(README.split())
    assert "in jeder der vier gemessenen Reihen lag der größte Aufwand näher an der Grenze derselben Datensätze als der kleinste" in flach
    assert "(nicht bei jedem Schritt; bei KN ist der Unterschied nicht gesichert)" in flach


def test_reihen_schritt_ohne_zweiten_punkt():
    assert E.reihen_schritt(50, "fest", 2) is None


def test_falle_sicher_im_falschen_modell():
    v = E.modellvergleich(500, "fest", 1000, 2)
    in_readme(f"in {anteil(v.im_modell)} weniger als 2 hinter der besten, gegen die Wahrheit nur in {anteil(v.wahr)}")
    k1, k5 = E.modellvergleich(100, "kn", 2, 2), E.modellvergleich(500, "kn", 2, 2)
    assert k5.im_modell == 1.0 and k5.anzahl == 1000
    in_readme(f"KN mit δ_KN = 2: im Modell {anteil(k1.im_modell)} (m = 100) bzw. in allen 1 000 Datensätzen (m = 500), gegen die Wahrheit {anteil(k1.wahr)} bzw. {anteil(k5.wahr)}")
    zaehl = {}
    for delta in (2, 5):
        a = b = nichts = 0
        for m in (100, 500):
            for art, w in E.verfahren_schluessel(m):
                art_, text = ev.verdict_modell(E.modellvergleich(m, art, w, delta), delta)
                if text.startswith("Im geschätzten Modell"):
                    a += 1
                elif text.startswith("Hier liegt die Wahl schon"):
                    b += 1
                else:
                    nichts += 1
        zaehl[delta] = (a, b, nichts)
    assert zaehl == {2: (8, 2, 5), 5: (2, 7, 6)}
    in_readme("Von den 15 vorgerechneten Zellen liegt die Quote im Modell bei 8 gesichert")
    in_readme("bei 2 gesichert **darunter**")
    in_readme("bei 5 ist kein Unterschied gesichert")
    in_readme("Bei δ = 5 sind es 2 über, 7 darunter und 6 ohne gesicherten Unterschied")
    for n in (10, 20):
        assert ev.verdict_modell(E.modellvergleich(500, "fest", n, 2), 2)[1].startswith("Hier liegt die Wahl schon")
    z = E.modellvergleich(500, "fest", 10, 2)
    in_readme(f"{p(z.im_modell)} gegen {anteil(z.wahr)} bei 10")
    z = E.modellvergleich(100, "fest", 10, 2)
    assert "kein Unterschied gesichert" in ev.verdict_modell(z, 2)[1]
    in_readme(f"m = 100 mit 10 Läufen: {p(z.im_modell)} gegen {anteil(z.wahr)}")


def test_sicher_anteile():
    a = E.modellvergleich(100, "fest", 100, 2)
    in_readme(f"sind {anteil(a.sicher)} aller Datensätze „sicher“, {anteil(a.sicher_nicht_beste)} „sicher“ und nicht die wahre beste, {anteil(a.sicher_nicht_gut)} „sicher“ und nicht weniger als 2")
    b = E.modellvergleich(500, "fest", 1000, 2)
    in_readme(f"Bei m = 500 mit 1 000 Läufen: {p(b.sicher)} / {p(b.sicher_nicht_beste)} / {p(b.sicher_nicht_gut)} %")
    # in diesen beiden Zellen trifft das meiste „sicher und nicht die beste“ den fast gleich guten Zweiten (die einzige andere gute Wahl)
    for v in (a, b):
        assert v.sicher_nicht_gut < 0.5 * v.sicher_nicht_beste
    assert [E.namen()[i] for i in np.flatnonzero(E.wahre_kosten() - E.wahre_kosten().min() < 2)] == ["(2,4,4)", "(3,3,4)"]


def test_eine_quelle():
    werte = [E.quellen_quoten(m, 2) for m in M_ALLE]
    assert all(q[j].wert == 1.0 for q in werte for j in (0, 1, 2))
    in_readme(" / ".join([p(q[3].wert) for q in werte[:5]] + [p(werte[5][3].wert, 2)]) + " % (m = 50 … 2 000)")
    in_readme("λ, Einfahrt und Prüfung allein ergeben bei jedem m in allen 4 000 Datensätzen")
    assert E.werte()["quellen_fehler"] <= 1.1e-8
    in_readme("höchstens 1,1·10⁻⁸")


def test_laderampe_allein_schlechter_als_alle_vier():
    allein = {m: E.quellen_quoten(m, 2)[3].wert for m in M_ALLE}
    alle = {m: E.grenz_quote(m, 2).wert for m in M_ALLE}
    assert [m for m in M_ALLE if allein[m] < alle[m]] == [50, 100, 200]
    flach = " ".join(README.split())
    assert "(" + ", ".join(f"{p(allein[m])} gegen {anteil(alle[m])}" for m in (50, 100, 200)) + "); ab m = 500 liegt sie darüber" in flach
    for m in (50, 100, 200):
        assert "also schlechter als alle vier zusammen" in ev.verdict_quellen(alle[m], [q.wert for q in E.quellen_quoten(m, 2)], "abcd", 2)[1]


def test_ersatzmodell_pcs_abweichung():
    abw = {m: E.ersatz_abweichung(m, "pcs") for m in M_ALLE}
    assert max(abs(v) for v in abw.values()) == pytest.approx(abw[2000])
    assert max(abs(E.ersatz_abweichung(m, "pgs2")) for m in M_ALLE) <= 0.15 + 1e-9
    assert abs(abw[50]) < 0.2 and abs(abw[100]) < 0.2 and abw[500] > 0 and abw[2000] > 0
    flach = " ".join(README.split())
    assert f"bei m = 500 um {zahl(abw[500], 1)} und bei m = 2 000 um {zahl(abw[2000], 1)} Punkte über der des Ersatzmodells" in flach
    assert "bei m = 50 und 100 weicht sie um weniger als 0,2 Punkte ab" in flach and "um höchstens 0,15" in flach
    gewinne = [E.regeln(2000)[r]["pcs"][1] for r in ("haeufigste_beste", "median")]
    assert all(zahl(g, 1) == "0,4" and g < abw[2000] for g in gewinne)
    assert "bei m = 2 000 (je +0,4) sind damit kleiner als diese Abweichung" in flach


def test_zuteilregel_pcs_nur_bei_100_und_500_gesichert():
    for m, gesichert in ((100, True), (500, True), (2000, False)):
        _, diff, se = E.zuteilung(m)["varianten"]["pilot"]["pcs"]
        assert diff < 0 and (-diff > 3 * se) == gesichert, m


def test_aufteilungen():
    z = {m: E.zuteilung(m)["varianten"] for m in (100, 500, 2000)}
    for label, key in (("Zuteilregel ohne Wahrheit", "pilot"), ("dieselbe Regel mit wahren Raten (Orakel)", "orakel"), ("beste feste Aufteilung, mit Wahrheit ausgesucht", "fest")):
        in_readme(f"| {label} | " + " | ".join(pkt(z[m][key]["pgs2"][1]) for m in (100, 500, 2000)) + " |")
    fest = [E.zuteilung(m)["fest_zehntel"] for m in (100, 500, 2000)]
    in_readme(", ".join("/".join(str(v) for v in f) for f in fest[:2]) + " und " + "/".join(str(v) for v in fest[2]))
    assert all(z[m]["pilot"]["pcs"][1] < 0 for m in z)
    flach = " ".join(README.split())
    assert "die PCS bei m = 100 und 500 (um " + " / ".join(zahl(-z[m]["pilot"]["pcs"][1], 1) for m in (100, 500)) + " Punkte)" in flach
    assert f"bei m = 2 000 ist der Unterschied ({zahl(-z[2000]['pilot']['pcs'][1], 1)} Punkte) nicht gesichert" in flach
    assert all(E.zuteilung(m)["datensaetze"] == 20_000 for m in z)
    assert z[100]["fest"]["pgs2"][1] == pytest.approx(4.9, abs=0.05)
    in_readme("um 4,9 Punkte")
    in_readme(f"von {p(E.grenz_quote(100, 2).wert)} auf {anteil(E.grenz_quote(200, 2).wert)}")
    assert 100 * (E.grenz_quote(200, 2).wert - E.grenz_quote(100, 2).wert) > z[100]["fest"]["pgs2"][1]


def test_posterior_regeln():
    for label, regel in (("häufigste Beste im Posterior", "haeufigste_beste"), ("kleinster Median", "median"), ("kleinstes 95-%-Quantil (anderes Ziel)", "quantil95")):
        pcs = " / ".join(pkt(E.regeln(m)[regel]["pcs"][1]) for m in (50, 100, 500, 2000))
        pgs = " / ".join(pkt(E.regeln(m)[regel]["pgs2"][1]) for m in (50, 100, 500, 2000))
        in_readme(f"| {label} | {pcs} | {pgs} |")
    gewinne = [E.regeln(m)[r][k][1] for m in M_ALLE for r in ("haeufigste_beste", "median", "quantil95") for k in ("pcs", "pgs2", "pgs5")]
    assert len(gewinne) == 54 and max(gewinne) < 5.0
    in_readme(f"In allen 54 gemessenen Zellen (6 m × 3 Regeln × PCS, PGS(2), PGS(5)) hob keine Regel die Quote um 5 Punkte; der größte Gewinn war {pkt(max(gewinne))} Punkte")
    q = [E.regeln(m)["quantil95"]["pgs5"][1] for m in (50, 100)]
    assert all(v > 0 for v in q)
    in_readme(f"um {zahl(q[0], 1)} und {zahl(q[1], 1)} Punkte")


def test_familie_regeln():
    fr = E.familie_regeln()
    assert len(fr["zellen"]) == 6 and fr["instanzen"] == 60 and fr["datensaetze"] == 500
    spanne = {r: (min(z[i] for z in fr["mittel"]), max(z[i] for z in fr["mittel"])) for i, r in enumerate(fr["regeln"])}
    groesste = max(g[0] for g in fr["groesste"])
    in_readme(f"änderte „häufigste Beste“ die mittlere PCS um {pkt(spanne['haeufigste_beste'][0])} bis {pkt(spanne['haeufigste_beste'][1])} Punkte (einzelne Instanzen bis {pkt(groesste)})")
    in_readme(f"„kleinster Median“ um {pkt(spanne['median'][0])} bis {pkt(spanne['median'][1])}, die Quantilregel um {pkt(spanne['quantil95'][0])} bis {pkt(spanne['quantil95'][1])}")


def test_ersatzmodell_pruefung():
    pruef = E.meta_pruefung()
    gleich = [pruef[str(m)]["gleiche_wahl"] for m in M_ALLE]
    urteil = min(pruef[str(m)]["gleiches_pgs2"] for m in M_ALLE)
    in_readme(f"gleiche Wahl in {p(min(gleich))} bis {p(max(gleich))} % (je m)")
    assert urteil >= 0.992
    in_readme("gleiches PGS(2)-Urteil in mindestens 99,2 % je m")


@pytest.mark.parametrize("m,werte", [(50, (1.0, 0.753, 0.518, 0.360, 0.243)), (500, (1.0, 0.998, 0.910, 0.693, 0.470))])
def test_zweites_beispiel_reaktionsunterschied(m, werte):
    med = [ev.familie(1, h, 0.05, m, "ungünstig")[1].median for h in (0.0, 0.1, 0.25, 0.5, 1.0)]
    assert med[0] == 1.0
    assert med == pytest.approx(list(werte), abs=0.004)
    assert all(a >= b for a, b in zip(med, med[1:]))                    # Median fällt mit h
    zeile = next(z for z in README.splitlines() if z.startswith(f"| m = {m} |"))
    genannt = [float(t.replace("%", "").replace(",", ".")) / 100 for t in zeile.split("|")[2:-1]]
    assert genannt == pytest.approx(med, abs=0.004)                     # live gerechnet: Band statt Zeichenvergleich


@pytest.mark.parametrize("lage,werte", [("ungünstig", (0.407, 0.693, 0.912, 0.994)), ("gestreut", (0.548, 0.826, 0.970, 0.999))])
def test_zweites_beispiel_abstand_und_andere_seeds(lage, werte):
    med = [ev.familie(1, 0.5, g, 500, lage)[1].median for g in (0.02, 0.05, 0.1, 0.2)]
    assert med == pytest.approx(list(werte), abs=0.004)
    assert all(a <= b for a, b in zip(med, med[1:]))                    # Median steigt mit dem Abstand
    zeile = next(z for z in README.splitlines() if z.startswith("Bei h = 0,5 und m = 500 und Abstand"))
    teil = zeile.split(f"{lage} ")[1].split(" %")[0]
    assert [float(t.replace(",", ".")) / 100 for t in teil.split(" / ")] == pytest.approx(med, abs=0.004)
    for seed in (2, 3):
        andere = [ev.familie(seed, 0.5, g, 500, lage)[1].median for g in (0.02, 0.05, 0.1, 0.2)]
        assert max(abs(a - b) for a, b in zip(med, andere)) < 0.03


def test_zweites_beispiel_nullprobe_mit_ersatzregel():
    inst, zelle = ev.familie(1, 0.0, 0.05, 50, "ungünstig")
    assert np.all(zelle.pcs == 1.0) and zelle.pcs.size == 400
    assert 0.01 < zelle.ersatz_anteil < 0.03                    # auch dort richtig, wo im Schätzmodell nichts stabil ist
    lo, hi = zelle.spanne_beste
    assert lo == pytest.approx(1.40, abs=0.05) and hi == pytest.approx(7.69, abs=0.4)
    in_readme("zwischen 1,40 und 7,69 liegt (5 bis 95 % der Datensätze mit stabiler Station; wahr 2,33)")
    in_readme("bei m = 50 in 1,85 % der Paare")
    assert F.DURCHLAUFZEIT_WAHR == pytest.approx(2.33, abs=0.004)


def test_feste_zahlen_der_app_texte():
    import ema_daten as D
    import ema_kette as KE
    import ema_make_data as MD
    import ema_regeln as RG
    import ema_vehikel as V

    assert len(V.verteilungen(15)) == 15 and "15 Verteilungen" in APP
    assert (V.C1, V.C2, V.C3, V.KRAEFTE, V.SCHICHT, V.ABWEISUNG) == (12, 8, 8, 10, 8.0, 3.0) and "Plätze 12, 8 und 8" in APP
    assert KE.ZUSTAENDE == 1053 and "1 053 Zustände" in APP
    assert list(D.WAHR) == [18.0, 12.0, 8.0, 6.0]
    assert MD.DATENSAETZE == 4000 and "4 000 vorgerechnete Datensätze" in APP
    assert MD.POSTERIOR_B == 1000 and "1 000 Ziehungen je Datensatz" in APP
    assert len(RG.kompositionen(10, 4, 1, 7)) == 84 and "aus 84 Aufteilungen" in APP
    assert MD.KN_N0 == 20
    assert (MD.ZUTEIL_DATENSAETZE, MD.ZUTEIL_ABSTIMMEN, MD.ENTWURF) == (20_000, 10_000, 2000)
    in_readme("20 000 Datensätze")
    in_readme("auf 10 000 getrennten Datensätzen")
    in_readme("2 000 exakt gerechnete Entwurfspunkte")
    assert E.PFAD.stat().st_size / 1e6 == pytest.approx(0.2, abs=0.06)
    assert "(M/G/1)" in APP and (F.K, F.ARTEN, F.LAMBDA, F.THETA) == (10, 3, 1.0, 0.7)
