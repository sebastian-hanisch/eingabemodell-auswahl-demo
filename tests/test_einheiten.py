"""Kleine Einheiten an Mini-Instanzen, von Hand gerechnet."""

import math

import numpy as np
import pytest

import ema_auswahl as AW
import ema_daten as D
import ema_family as F
import ema_kette as KE
import ema_meta as M
import ema_regeln as RG
import ema_rng as R
import ema_schichten as S
import ema_vehikel as V


# --- Daten ---------------------------------------------------------------------------------------------------------------------------------------

def test_schaetzer_ist_m_durch_summe_der_zeiten():
    # Zeiten T_i = E_i / Rate: wahre Rate 6, Einheitszahlen mit Summe 4 bei m = 3 -> 3 / (4/6) = 4,5
    assert D.raten_schaetzen(3, 4.0, wahr=6.0) == pytest.approx(4.5)
    assert D.raten_schaetzen(3, 4.0, wahr=6.0) == pytest.approx(3 / sum([1.0 / 6, 1.0 / 6, 2.0 / 6]))


def test_exponentialsummen_sind_geschachtelt_und_die_einheitszahlen_exponentiell():
    starts = D.datensatz_starts(5, 3)
    s = D.exponential_summen(starts, [2, 5])
    j = np.arange(5)
    von_hand = -np.log(1.0 - R.uniform_bei(starts[1, 2], j))
    assert s[1, 2, 0] == pytest.approx(von_hand[:2].sum(), rel=1e-12)
    assert s[1, 2, 1] == pytest.approx(von_hand.sum(), rel=1e-12)
    assert np.allclose(D.exponential_summen(starts, [5], block=7)[..., 0], s[..., 1], rtol=1e-12)   # Stückelung ändert nichts


def test_datensaetze_haengen_nicht_an_der_stueckelung_und_sind_ueber_m_geschachtelt():
    a = D.datensaetze(9, 50, 6)
    assert np.allclose(D.datensaetze(9, 50, 2, d0=4), a[4:6], rtol=1e-12)
    s50 = D.exponential_summen(D.datensatz_starts(9, 1), [50, 100])
    assert 50 / s50[0, :, 0] * D.WAHR == pytest.approx(a[0], rel=1e-12)
    assert np.all(s50[0, :, 1] > s50[0, :, 0])
    with pytest.raises(ValueError):
        D.datensaetze(1, 1, 3)
    assert D.datensaetze(1, 2, 3).shape == (3, 4)                    # Randfall m = 2


# --- Auswahlregeln --------------------------------------------------------------------------------------------------------------------------------

def test_grenzwahl_nimmt_die_kleinsten_kosten_und_den_groessten_ertrag():
    assert AW.grenzwahl([5.0, 3.0, 4.0]) == 1
    assert list(AW.grenzwahl([[5.0, 3.0], [1.0, 2.0]])) == [1, 0]
    # Gleichstand: die Zufallszahl entscheidet
    assert AW.grenzwahl(np.array([2.0, 2.0, 3.0]), zufall=np.array([0.1, 0.9, 0.99])) == 1
    assert AW.grenzwahl(np.array([2.0, 2.0, 3.0]), zufall=np.array([0.9, 0.1, 0.99])) == 0


def test_vorzeichen_wird_nur_an_einer_stelle_gedreht():
    assert list(V.ertrag([2.0, 7.0])) == [-2.0, -7.0]
    konstante = np.array([80.4, 83.7, 80.5])
    assert AW.grenzwahl(konstante) == AW.grenzwahl(konstante + 1000.0) == 0       # gemeinsame Konstante ändert die Wahl nie


def test_gut_ist_streng_weniger_als_delta():
    assert list(AW.ist_gut(np.array([0.0, 1.999, 2.0, 2.001]), 2)) == [True, True, False, False]
    wahr = [80.0, 80.111, 83.231]
    modell = [90.0, 91.0, 89.0]                          # im Modell ist die dritte die beste
    assert list(AW.gut_gegen_wahrheit(wahr, [0, 1, 2], 2)) == [True, True, False]
    assert list(AW.gut_im_modell(np.array([modell] * 3), np.array([0, 1, 2]), 2)) == [True, False, True]


def test_z_bonferroni():
    assert AW.z_bonferroni(2, 0.05) == pytest.approx(1.6448536, abs=1e-6)
    assert AW.z_bonferroni(15, 0.05) == pytest.approx(2.69011, abs=2e-4)          # Φ^-1(1 - 0,05/14)


def test_sicher_von_hand():
    # n = 8 je Variante, Varianzen 4 und 4 -> Schranke z · sqrt((4+4)/8) = z
    mittel = np.array([[-10.0, -12.0, -13.0]])
    var = np.array([[4.0, 4.0, 4.0]])
    assert AW.sicher(mittel, var, 8, [0], z=1.99)[0]
    assert not AW.sicher(mittel, var, 8, [0], z=2.01)[0]                   # gegen die zweite reicht es nicht
    assert not AW.sicher(mittel, var, 8, [1], z=1.0)[0]                    # die gewählte ist nicht vorn


class _FesteQuelle:
    """Beobachtung j der Variante i: Zahl aus einer Tabelle."""

    def __init__(self, tabelle):
        self.t = np.asarray(tabelle, dtype=float)

    def starts(self, wdh, var):
        wdh, var = np.broadcast_arrays(np.asarray(wdh), np.asarray(var))
        return np.zeros(var.shape, dtype=np.uint64)

    def aus_start(self, start, var, j, wdh=None):
        var, j = np.broadcast_arrays(np.asarray(var), np.asarray(j))
        return self.t[var, j]


def test_gleich_verteilt_mini():
    q = _FesteQuelle([[1.0, 3.0, 5.0, 7.0], [4.0, 4.0, 4.0, 4.0]])
    aus = AW.gleich_verteilt(q, 1, 2, [2, 4])
    wahl2, mittel2, var2 = aus[2]
    assert list(mittel2[0]) == [2.0, 4.0] and list(var2[0]) == [2.0, 0.0] and wahl2[0] == 1
    wahl4, mittel4, var4 = aus[4]
    assert list(mittel4[0]) == [4.0, 4.0] and var4[0, 0] == pytest.approx(20.0 / 3.0)
    assert wahl4[0] in (0, 1)
    with pytest.raises(ValueError):
        AW.gleich_verteilt(q, 1, 2, [4, 2])


# --- Kette und Schichten --------------------------------------------------------------------------------------------------------------------------

def test_kette_gegenproben_des_vehikels():
    vert = V.verteilungen(15)
    kosten = KE.kosten_matrix(vert, D.WAHR[None, :])[0]
    ordnung = np.argsort(kosten)
    assert vert[ordnung[0]] == (3, 3, 4)
    assert kosten[ordnung[0]] == pytest.approx(80.488, abs=5e-4)
    assert kosten[ordnung[1]] - kosten[ordnung[0]] == pytest.approx(0.111, abs=5e-4)
    assert kosten[ordnung[2]] - kosten[ordnung[0]] == pytest.approx(3.231, abs=5e-4)
    assert kosten[ordnung[3]] - kosten[ordnung[0]] == pytest.approx(29.72, abs=5e-3)


def test_kette_stimmt_mit_der_kopierten_referenz_bei_fremden_raten():
    for raten in ([18.0, 12.0, 8.0, 6.0], [21.3, 10.4, 9.1, 5.2], [14.0, 13.5, 7.0, 6.9]):
        for s in ((2, 2, 6), (4, 4, 2), (3, 3, 4)):
            ref = V.wahrheit(s, lam=raten[0], raten=tuple(raten[1:]))
            assert KE.kosten_matrix([s], np.array([raten]))[0, 0] == pytest.approx(ref, rel=1e-9)


def test_kette_haengt_nicht_an_der_blockbildung():
    raten = D.datensaetze(3, 100, 3)
    vert = V.verteilungen(15)
    assert np.allclose(KE.kosten_matrix(vert, raten, block=15), KE.kosten_matrix(vert, raten, block=45), rtol=1e-11)


def test_naechste_gleichverteilte_entspricht_dem_strom():
    start = R.strom_start(1, 2, np.arange(5))
    z = start.copy()
    for j in range(4):
        assert np.array_equal(S.naechste_gleichverteilte(z), R.uniform_bei(start, j))


def test_schicht_ist_bitgleich_zur_kopierten_einzelschleife():
    for i, s in enumerate(((3, 3, 4), (2, 6, 2), (6, 2, 2))):
        raten = (17.0 + i, 11.0, 8.5, 6.2)
        start = R.strom_start(77, i)
        kosten, _ = V.simuliere_langsam(s, start, lam=raten[0], raten=raten[1:])
        assert S.simuliere_je_strom(s, raten, [start])[0] == pytest.approx(kosten, rel=1e-12)


def test_schichten_haengen_nicht_an_der_gruppe():
    starts = R.strom_start(3, 4, np.arange(300))
    raten = np.where((np.arange(300) % 2 == 0)[:, None], D.WAHR, D.WAHR * 1.2)
    servers = np.array(V.verteilungen(15))[np.arange(300) % 15]
    alle = S.simuliere_je_strom(servers, raten, starts, block=64)
    einzeln = np.array([S.simuliere_je_strom(servers[i], raten[i], [starts[i]])[0] for i in range(0, 300, 23)])
    assert np.allclose(alle[::23], einzeln, rtol=1e-12)
    assert np.all(alle > 0)


def test_schichtquelle_liefert_ertraege_je_schluessel():
    q = S.SchichtQuelle(np.array([D.WAHR, D.WAHR * 1.1]), V.verteilungen(15), seed=4, schluessel=100)
    wdh = np.array([0, 1])
    start = q.starts(wdh, np.array([3, 3]))
    y = q.aus_start(start, np.array([3, 3]), np.array([0, 0]), wdh)
    assert np.all(y < 0)                                                   # Ertrag = minus Kosten
    assert np.array_equal(y, q.aus_start(start, np.array([3, 3]), np.array([0, 0]), wdh))
    assert y[0] != y[1]


# --- Zweites Beispiel -----------------------------------------------------------------------------------------------------------------------------

def test_mix_und_zuschlaege():
    w = np.array([[1.0, 0.0, 0.0]])
    assert F.mix(0.0, w)[0] == pytest.approx([1 / 3] * 3)
    assert F.mix(0.5, w)[0] == pytest.approx([2 / 3, 1 / 6, 1 / 6])
    e = np.zeros(8) + 1.0
    assert list(F.zuschlaege("ungünstig", 0.2, e)) == [0.0] + [0.2] * 9
    c = F.zuschlaege("gestreut", 0.2, e)
    assert c[0] == 0.0 and c[1] == 0.2 and c[2:] == pytest.approx([0.6] * 8)
    with pytest.raises(ValueError):
        F.zuschlaege("x", 0.1, e)


def test_instanzen_liegen_auf_dem_simplex():
    inst = F.instanzen(3, 20)
    assert inst.w.shape == (20, 10, 3) and np.allclose(inst.w.sum(axis=2), 1.0) and np.all(inst.w >= 0)
    assert inst.e.shape == (20, 8) and np.all(inst.e > 0)


def test_pk_wert_instabil_ist_unendlich_und_ersatzregel():
    kosten, rho = F.pk_wert([2.0], np.eye(3), [[0.6, 0.7, 0.55]], [0.0, 0.0, 0.0])
    assert np.all(np.isinf(kosten)) and rho[0] == pytest.approx([1.2, 1.4, 1.1])
    assert F.ersatzregel(rho, [0.0, 0.0, 0.0])[0] == 2
    wahl, ohne = F.wahl_je_datensatz([2.0], np.eye(3), [[0.6, 0.7, 0.55]], [0.0, 0.0, 0.0])
    assert wahl[0] == 2 and ohne[0]
    # gleiche Auslastung: das kleinste c
    assert F.ersatzregel([[1.2, 1.2, 1.2]], [0.5, 0.1, 0.3])[0] == 1


def test_familie_datensaetze_schaetzen_rate_und_mittel():
    lam, theta = F.datensaetze(2, 5000, 50)
    assert lam.shape == (50,) and theta.shape == (50, 3)
    assert np.mean(lam) == pytest.approx(1.0, abs=0.01) and np.mean(theta) == pytest.approx(0.7, abs=0.005)


# --- Gegenmittel (nur Erzeuger) -------------------------------------------------------------------------------------------------------------------

def test_regeln_mini():
    # 3 Ziehungen, 3 Varianten
    f = np.array([[1.0, 2.0, 3.0],
                  [1.0, 2.0, 3.0],
                  [9.0, 2.0, 3.0]])
    assert RG.regel_haeufigste_beste(f) == 0                    # Variante 0 ist in 2 von 3 Ziehungen die billigste
    assert RG.regel_median(f) == 0                              # Mediane 1, 2, 3
    assert RG.regel_quantil(f, 0.95) == 1                       # 95-%-Quantil von Variante 0 ist groß
    assert RG.regel_median(np.array([[1.0, 2.0], [5.0, 2.0], [5.0, 2.0]])) == 1


def test_gamma_ziehungen_haben_die_richtigen_momente_und_sind_reproduzierbar():
    start = R.strom_start(1, 2, np.arange(200_000))
    for form in (1.0, 7.0, 500.0):
        g = RG.gamma_ziehungen(start, form)
        assert g.mean() == pytest.approx(form, rel=0.01) and g.var() == pytest.approx(form, rel=0.03)
        assert np.all(g > 0)
    assert np.array_equal(RG.gamma_ziehungen(start[:10], 7.0), RG.gamma_ziehungen(start[:10], 7.0))
    with pytest.raises(ValueError):
        RG.gamma_ziehungen(start[:3], 0.5)


def test_kompositionen_und_gleiche_zuerst():
    k = RG.kompositionen(8)
    assert len(k) == math.comb(11, 3) == 165 and np.all(k.sum(axis=1) == 8)
    fest = RG.kompositionen(10, 4, 1, 7)
    assert len(fest) == 84 and fest.min() == 1 and fest.max() == 7
    assert list(RG.gleiche_zuerst(k)[0]) == [2, 2, 2, 2]


def test_fehlentscheidungs_summe_von_hand():
    # zwei Varianten, Abstand 3, Unterschied der Ableitungen nur in Quelle 0: sd = |Δg| / sqrt(n0)
    kosten = np.array([[10.0, 13.0]])
    g = np.zeros((1, 2, 4))
    g[0, 1, 0] = 12.0
    anzahlen = np.array([[16, 1, 1, 1], [4, 1, 1, 1]])
    ziel = RG.fehlentscheidungs_summe(kosten, g, anzahlen, 2.0)[0]

    def phi(z):
        return 0.5 * (1 + math.erf(z / math.sqrt(2)))

    assert ziel == pytest.approx([phi(-1.0), phi(-0.5)], rel=1e-9)
    # Abstand nicht größer als delta: zählt nicht
    assert RG.fehlentscheidungs_summe(kosten, g, anzahlen, 3.0)[0] == pytest.approx([0.0, 0.0])


def test_zuteilen_gibt_der_wichtigen_quelle_mehr_und_bei_gleichstand_gleich_viel():
    kosten = np.array([[10.0, 13.0], [10.0, 10.5]])
    g = np.zeros((2, 2, 4))
    g[:, 1, 3] = 12.0                               # nur Quelle 3 bewegt den Abstand
    gitter = RG.kompositionen(8)
    zu = RG.zuteilen(kosten, g, pilot=10, schritt=5, gitter=gitter, delta=2.0)
    assert list(zu[0]) == [0, 0, 0, 8]
    assert list(zu[1]) == [2, 2, 2, 2]              # keine Variante mehr als delta teurer: alle Zielwerte gleich


def test_ersatzmodell_merkmale_und_anpassung_einer_bekannten_funktion():
    assert M.merkmale(D.WAHR[None]).shape == (1, 495)
    assert M.merkmale(D.WAHR[None])[0, 0] == 1.0 and np.count_nonzero(M.merkmale(D.WAHR[None])) == 1
    punkte = M.entwurfspunkte(1, 600)
    z = np.log(punkte / D.WAHR)
    kosten = np.exp(4.0 + z @ np.array([[0.5], [-0.2], [0.1], [-0.7]]) + 0.3 * (z[:, :1] ** 2))
    koeff = M.anpassen(punkte, kosten)
    neu = M.entwurfspunkte(2, 100)
    zn = np.log(neu / D.WAHR)
    soll = np.exp(4.0 + zn @ np.array([[0.5], [-0.2], [0.1], [-0.7]]) + 0.3 * (zn[:, :1] ** 2))
    assert M.vorhersage(neu, koeff) == pytest.approx(soll, rel=1e-6)
    grad = M.gradienten(D.WAHR[None], koeff)[0, 0]
    assert grad / math.exp(4.0) == pytest.approx([0.5, -0.2, 0.1, -0.7], abs=1e-4)


def test_vorratsquelle_liefert_dieselben_laeufe_und_dieselbe_wahl():
    import ema_kn as KN

    raten = D.datensaetze(3, 100, 1)
    a = S.SchichtQuelle(raten, V.verteilungen(15), seed=4, schluessel=100)
    b = S.VorratsQuelle(S.SchichtQuelle(raten, V.verteilungen(15), seed=4, schluessel=100), 64)
    var, j = np.broadcast_arrays(np.array([2, 5, 2])[:, None], np.array([0, 70, 3])[None, :])
    wdh = np.zeros(var.shape, dtype=int)
    assert np.array_equal(a.aus_start(a.starts(wdh, var), var, j, wdh), b.aus_start(b.starts(wdh, var), var, j, wdh))
    ea = KN.kn(a, 1, 15, 5.0, 20)
    eb = KN.kn(S.VorratsQuelle(S.SchichtQuelle(raten, V.verteilungen(15), seed=4, schluessel=100), 128), 1, 15, 5.0, 20)
    assert ea.wahl[0] == eb.wahl[0] and np.array_equal(ea.N, eb.N)
    with pytest.raises(ValueError):
        b.aus_start(None, np.array([0, 1]), np.array([0, 0]), np.array([0, 1]))
