"""Die vorgerechneten Dateien: Form, Prüfsumme und eine kleine neu gerechnete Teilmenge (die größere Teilmenge prüft
`python tools/ema_make_data.py --check`). Neu gerechnet wird mit Toleranz auf den Kosten, nicht bitgenau."""

import json

import numpy as np

import ema_auswahl as AW
import ema_daten as D
import ema_ergebnisse as E
import ema_kette as KE
import ema_make_data as MD
import ema_meta as M
import ema_vehikel as V


def test_pruefsumme_und_form():
    inhalt = json.loads(E.PFAD.read_text(encoding="utf-8"))
    assert inhalt["pruefsumme"] == E.pruefsumme(inhalt["werte"])
    assert inhalt["form"] == {"m_werte": list(MD.M_WERTE), "datensaetze": 4000, "k": 15, "posterior": 1000, "kn_n0": 20}
    assert inhalt["seeds"] == {"messung": MD.MESS_SEED, "entwurf": MD.ENTWURF_SEED, "abstimmen": MD.ABSTIMM_SEED}
    assert len({MD.MESS_SEED, MD.ENTWURF_SEED, MD.ABSTIMM_SEED}) == 3
    assert E.PFAD.stat().st_size < 2_000_000 and MD.META.stat().st_size < 200_000


def test_zellen_haben_die_angekuendigten_groessen():
    w = E.werte()
    for m in MD.M_WERTE:
        assert len(w["grenze"][str(m)]) == 4000
        assert all(len(w["quellen"][str(m)][str(j)]) == 4000 for j in range(4))
    assert sorted(w["echt"]) == ["100", "500"]
    assert sorted(map(int, w["echt"]["100"]["fest"])) == [10, 20, 50, 100]
    assert sorted(map(int, w["echt"]["500"]["fest"])) == [10, 20, 50, 100, 200, 500, 1000]
    for m in ("100", "500"):
        for art, n, anzahl in (("fest", "10", 2000), ("fest", "100", 2000), ("kn", "5", 2000), ("kn", "2", 1000)):
            z = w["echt"][m][art][n]
            assert len(z["wahl"]) == len(z["modell_gut2"]) == len(z["modell_gut5"]) == anzahl
        assert w["echt"][m]["kn"]["2"]["abgeschnitten"] == 0 and w["echt"][m]["kn"]["5"]["abgeschnitten"] == 0
    assert len(w["echt"]["500"]["fest"]["1000"]["wahl"]) == 1000
    assert sorted(w["zuteilung"]) == ["100", "2000", "500"]
    assert w["quellen_fehler"] < 1e-6


def test_wahre_kosten_der_datei_stimmen_mit_der_kette():
    assert np.allclose(E.werte()["wahr_kosten"], E.wahre_kosten(), atol=2e-6)


def test_grenzwahlen_neu_gerechnet():
    vert = V.verteilungen(15)
    for m in MD.M_WERTE:
        stellen = [0, 1234, 3999]
        raten = np.concatenate([D.datensaetze(MD.MESS_SEED, m, 1, d) for d in stellen])
        kosten = KE.kosten_matrix(vert, raten)
        assert np.all(AW.abstand_zur_besten(kosten, E.grenz_wahlen(m)[stellen]) < 1e-6), m


def test_eine_quelle_gegen_die_exakte_kette_statt_der_interpolation():
    vert = V.verteilungen(15)
    for m in (50, 500):
        raten = D.datensaetze(MD.MESS_SEED, m, 6)
        for j in range(4):
            teil = np.tile(D.WAHR, (6, 1))
            teil[:, j] = raten[:, j]
            kosten = KE.kosten_matrix(vert, teil)
            gespeichert = E.dekodieren(E.werte()["quellen"][str(m)][str(j)])[:6]
            assert np.all(AW.abstand_zur_besten(kosten, gespeichert) < 1e-6), (m, j)


def test_echte_verfahren_erste_datensaetze_neu_gerechnet():
    raten = D.datensaetze(MD.MESS_SEED, 100, 4)
    aus = MD.echt_fest(100, 0, 4, (10, 20), raten)
    for n in (10, 20):
        assert E.kodieren(aus[n][0]) == E.werte()["echt"]["100"]["fest"][str(n)]["wahl"][:4]
        assert E.bits(aus[n][1]) == E.werte()["echt"]["100"]["fest"][str(n)]["sicher"][:4]
    e = MD.echt_kn(100, 5, 0, 2, raten)
    assert E.kodieren(e.wahl) == E.werte()["echt"]["100"]["kn"]["5"]["wahl"][:2]


def test_regeln_erste_datensaetze_neu_gerechnet():
    koeff = np.load(MD.META)["koeff"]
    probe = MD.regel_wahlen(100, koeff, 0, 4, D.datensaetze(MD.MESS_SEED, 100, 4))
    gleich = sum(E.kodieren(probe[:, r])[i] == E.werte()["regeln_probe"]["100"][r][i] for r in range(4) for i in range(4))
    assert gleich >= 15                      # von 16; eine Abweichung wäre ein Gleichstand auf der letzten Binärstelle


def test_ersatzmodell_gegen_die_exakte_kette():
    koeff = np.load(MD.META)["koeff"]
    raten = D.datensaetze(MD.MESS_SEED, 500, 12)
    exakt = KE.kosten_matrix(V.verteilungen(15), raten)
    fehler = np.abs(M.vorhersage(raten, koeff) - exakt)
    nah = exakt <= exakt.min(axis=1, keepdims=True) + 10          # die Varianten, bei denen es auf die Reihenfolge ankommt
    assert np.median(fehler[nah]) < 0.1 and fehler[nah].max() < 0.6
