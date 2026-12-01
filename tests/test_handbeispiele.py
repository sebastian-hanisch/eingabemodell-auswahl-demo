"""Drei Beispiele zum Nachrechnen.

A. Zwei Varianten, ein geschätzter Parameter: B ist wahr um g teurer, der Schätzfehler e (Streuung σ/√m) verschiebt die Differenz um Δb·e; mit N Läufen
   je Variante (Laufstreuung σ_s) ist die Trefferquote Φ(g / √(Δb²σ²/m + 2σ_s²/N)).
B. Auftragsmix von Hand: geschätzt λ = 1 und θ̂ = (0,75; 0,65) statt 0,7.
C. Eine falsch geschätzte Rate an der Anlage, die anderen richtig."""

import math
from fractions import Fraction as Br

import numpy as np
import pytest

import ema_auswahl as AW
import ema_daten as D
import ema_ergebnisse as E
import ema_evaluation as ev
import ema_family as F
import ema_kette as KE


def _quote(g, db, sigma, m, N=None, sigma_s=10.0):
    streu = db ** 2 * sigma ** 2 / m + (0.0 if N is None else 2 * sigma_s ** 2 / N)
    return 1.0 if streu == 0 else 0.5 * (1 + math.erf(g / math.sqrt(streu) / math.sqrt(2)))


def test_beispiel_a_zahlen_und_regeln():
    for N, soll in ((50, 0.673), (200, 0.760), (800, 0.814), (None, 0.841)):
        assert _quote(1, 2, 1, 4, N) == pytest.approx(soll, abs=5e-4)
    assert _quote(1, 2, 1, 16) == pytest.approx(0.977, abs=5e-4)
    assert _quote(1, 2, 1, 16) == _quote(2, 2, 1, 4) == _quote(1, 1, 1, 4)           # viermal so viele Daten = doppelter Abstand = halber Unterschied
    assert _quote(1, 0, 1, 4) == 1.0                                                  # reagieren beide gleich, gibt es keinen Eingabefehler in der Wahl
    assert _quote(1, 0, 1, 4, 50) == pytest.approx(0.6915, abs=5e-5)
    assert _quote(1, 0, 1, 4, 800) == pytest.approx(0.977, abs=5e-4)


def test_beispiel_a_mit_der_grenzwahl_der_demo_nachgespielt():
    rng = np.random.default_rng(3)
    e = rng.normal(0.0, 0.5, 60_000)
    modell = np.stack([np.zeros_like(e), 1.0 + 2.0 * e], axis=1)
    assert np.mean(AW.grenzwahl(modell) == 0) == pytest.approx(0.8413, abs=0.007)
    # Δb = 0: der Fehler kürzt sich, die Grenzwahl ist immer richtig
    gleich = np.stack([5.0 + e, 6.0 + e], axis=1)
    assert np.all(AW.grenzwahl(gleich) == 0)


def test_beispiel_b_auftragsmix_von_hand():
    theta = np.array([[0.75, 0.65, 0.7]])
    wahr = np.array([[0.7, 0.7, 0.7]])
    anteile = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0]])
    w, _ = F.pk_wert([1.0], anteile, wahr, [0.0, 0.0, 0.0])
    assert w[0] == pytest.approx([7 / 3] * 3)
    k, _ = F.pk_wert([1.0], anteile, theta, [0.0, 0.0, 0.0])
    assert k[0, 0] == pytest.approx(3.0) and k[0, 1] == pytest.approx(float(Br(13, 7))) and k[0, 2] == pytest.approx(2.342, abs=5e-4)
    g = float(Br(7, 120)) * 2                                                          # wahrer Abstand 5 % von 7/3 = 7/60
    assert g == pytest.approx(0.05 * 7 / 3)
    assert k[0, 1] + g == pytest.approx(1.974, abs=5e-4)
    assert k[0, 1] + g < k[0, 0]                      # verschiedene Mischung: die wahr teurere B sieht besser aus als A
    assert k[0, 2] < k[0, 2] + g                                                        # gleiche Mischung: der Fehler kürzt sich


@pytest.mark.parametrize("rate,wahl,vorsprung,mehr", [(5.7, (2, 4, 4), 0.617, 0.111), (5.5, (2, 3, 5), 0.993, 3.231), (6.3, (3, 3, 4), None, 0.0)])
def test_beispiel_c_eine_verschobene_rate(rate, wahl, vorsprung, mehr):
    raten = D.WAHR.copy()
    raten[3] = rate
    modell = KE.kosten_matrix(E.verteilungen(), raten[None, :])[0]
    i = int(AW.grenzwahl(modell))
    assert E.verteilungen()[i] == wahl
    if vorsprung is not None:
        s = np.sort(modell)
        assert s[1] - s[0] == pytest.approx(vorsprung, abs=2e-3)
    wahr = E.wahre_kosten()
    assert wahr[i] - wahr.min() == pytest.approx(mehr, abs=5e-4)


def test_beispiel_c_in_der_app_und_der_standardfehler_einer_rate():
    v = ev.verschiebung(3, -5)
    assert v.rate == pytest.approx(5.7) and E.namen()[v.wahl] == "(2,4,4)" and v.abstand_wahr == pytest.approx(0.111, abs=5e-4)
    assert (6.0 - 5.5) / 6.0 == pytest.approx(0.0833, abs=5e-5)
    for m, relativ in ((100, 0.10), (500, 0.0447)):
        exakt = m / math.sqrt((m - 1) ** 2 * (m - 2))          # Streuung von m / Summe (inverse Gammaverteilung), auf die wahre Rate bezogen
        assert 1 / math.sqrt(m) == pytest.approx(relativ, abs=5e-5) and exakt == pytest.approx(relativ, abs=0.003)
