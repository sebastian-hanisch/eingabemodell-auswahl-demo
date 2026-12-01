"""Das zweite, selbst entworfene Beispiel „Auftragsmix“: zehn einfache Warteschlangen (M/G/1), nur der Grenzwert bei unendlich vielen Läufen.

Je Variante eine Station mit Ankunftsrate λ = 1. Ein Auftrag ist mit dem **bekannten** Anteil a_ij von der Art j (drei Arten) und dauert dann exponentiell
mit dem Mittel θ_j; wahr ist θ_j = 0,7 für alle Arten. Damit ist in Wahrheit jede Variante dieselbe M/M/1-Station mit mittlerer Durchlaufzeit 7/3; die
Varianten unterscheiden sich nur um feste Zeiten c_i, und Variante 0 (c_0 = 0) ist die beste. Geschätzt werden λ und θ_j aus je m Beobachtungen.

* Regler h: a_i = (1 − h)/3 + h·w_i mit w_i gleichverteilt auf dem Simplex. h = 0: Alle Varianten haben denselben Mix.
* Lage „ungünstig“: c_i = g für alle anderen. Lage „gestreut“: c_1 = g, c_i = g·(1 + 2·E_i) mit E_i exponentiell mit Mittel 1 für i ≥ 2.
* g in Anteilen der wahren Durchlaufzeit 7/3.
* Kosten = Durchlaufzeit nach Pollaczek-Khinchine + c_i; ist im Schätzmodell keine Variante stabil, entscheidet: kleinste Auslastung, dann kleinstes c."""

from dataclasses import dataclass

import numpy as np

import ema_daten as D
import ema_rng as R

K = 10
ARTEN = 3
LAMBDA = 1.0
THETA = 0.7
DURCHLAUFZEIT_WAHR = THETA / (1.0 - LAMBDA * THETA)          # 7/3
ZWECK_INSTANZEN = 54
ZWECK_DATEN_FAMILIE = 55
LAGEN = ("ungünstig", "gestreut")


@dataclass(frozen=True)
class Instanzen:
    w: np.ndarray       # (I, K, 3)  Punkte auf dem Simplex
    e: np.ndarray       # (I, K − 2) Exp(1) für die gestreute Lage


def instanzen(seed: int, anzahl: int = 400) -> Instanzen:
    """Zufällige Auftragsmischungen (gleichverteilt auf dem Simplex: normierte Exponentialzahlen) und die Zahlen der gestreuten Lage."""
    i = np.arange(anzahl, dtype=np.int64)
    start = R.strom_start(seed, ZWECK_INSTANZEN, i[:, None], np.arange(K, dtype=np.int64)[None, :])
    roh = -np.log1p(-R.uniform_bei(start[:, :, None], np.arange(ARTEN)[None, None, :]))
    e_start = R.strom_start(seed, ZWECK_INSTANZEN, i[:, None], K + np.arange(K - 2, dtype=np.int64)[None, :])
    e = -np.log1p(-R.uniform_bei(e_start, 0))
    return Instanzen(roh / roh.sum(axis=2, keepdims=True), e)


def mix(h: float, w) -> np.ndarray:
    """a_i = (1 − h)/3 + h·w_i."""
    return (1.0 - h) / ARTEN + h * np.asarray(w, dtype=np.float64)


def zuschlaege(lage: str, g: float, e) -> np.ndarray:
    """Feste Zeiten c_i für eine Instanz: c_0 = 0, sonst g (ungünstig) bzw. c_1 = g und c_i = g·(1 + 2·E_i) (gestreut)."""
    if lage not in LAGEN:
        raise ValueError("Lage: 'ungünstig' oder 'gestreut'")
    c = np.full(K, float(g))
    c[0] = 0.0
    if lage == "gestreut":
        c[2:] = g * (1.0 + 2.0 * np.asarray(e, dtype=np.float64))
    return c


def pk_wert(lam, anteile, theta, c):
    """Kosten je Datensatz und Variante: E S + λ·E S²/(2(1 − λ E S)) + c; instabil (λ E S ≥ 1): +∞. Gibt (Kosten, Auslastung) zurück.

    lam: (D,), theta: (D, 3), anteile: (k, 3), c: (k,)."""
    lam = np.atleast_1d(np.asarray(lam, dtype=np.float64))
    theta = np.atleast_2d(np.asarray(theta, dtype=np.float64))
    es = theta @ np.asarray(anteile, dtype=np.float64).T
    es2 = 2.0 * (theta * theta) @ np.asarray(anteile, dtype=np.float64).T
    rho = lam[:, None] * es
    stabil = rho < 1.0
    nenner = np.where(stabil, 2.0 * (1.0 - rho), 1.0)
    kosten = np.where(stabil, es + lam[:, None] * es2 / nenner + np.asarray(c, dtype=np.float64), np.inf)
    return kosten, rho


def ersatzregel(rho, c):
    """Ist im Schätzmodell nichts stabil: kleinste Auslastung, unter (bis auf Rundung) gleichen das kleinste c. rho: (D, k)."""
    rho = np.atleast_2d(rho)
    kandidat = rho <= rho.min(axis=1, keepdims=True) * (1.0 + 1e-12)
    return np.where(kandidat, np.asarray(c, dtype=np.float64)[None, :], np.inf).argmin(axis=1)


def wahl_je_datensatz(lam, anteile, theta, c):
    """Grenzwahl je Datensatz und die Maske „keine Variante stabil“ (dann gilt die Ersatzregel)."""
    kosten, rho = pk_wert(lam, anteile, theta, c)
    wahl = kosten.argmin(axis=1)
    ohne = ~np.isfinite(kosten).any(axis=1)
    if ohne.any():
        wahl[ohne] = ersatzregel(rho[ohne], c)
    return wahl, ohne


def datensaetze(seed: int, m: int, anzahl: int = 2000):
    """Geschätzte (λ, θ): λ̂ = m / Σ E, θ̂_j = θ · Σ E / m (Maximum Likelihood für Rate bzw. Mittel). Gibt (lam (D,), theta (D, 3))."""
    starts = D.datensatz_starts(seed, anzahl, 0, ZWECK_DATEN_FAMILIE)
    s = D.exponential_summen(starts, [m])[..., 0]
    return LAMBDA * m / s[:, 0], THETA * s[:, 1:] / m


@dataclass(frozen=True)
class Zelle:
    pcs: np.ndarray            # (I,)  Anteil der Datensätze mit richtiger Wahl, je Instanz
    ersatz_anteil: float       # Anteil (Instanz, Datensatz) ohne stabile Variante
    spanne_beste: tuple        # 5-%- und 95-%-Quantil des geschätzten Werts von Variante 0 über die Datensätze (Instanz 0)

    @property
    def median(self) -> float:
        return float(np.median(self.pcs))

    @property
    def q10(self) -> float:
        return float(np.quantile(self.pcs, 0.1))

    @property
    def q90(self) -> float:
        return float(np.quantile(self.pcs, 0.9))


def zelle(inst: Instanzen, lam, theta, h: float, g_anteil: float, lage: str) -> Zelle:
    """PCS bei unendlich vielen Läufen je Instanz. g_anteil: Abstand in Anteilen der wahren Durchlaufzeit 7/3."""
    g = g_anteil * DURCHLAUFZEIT_WAHR
    anzahl = inst.w.shape[0]
    pcs = np.empty(anzahl)
    ersatz = 0.0
    spanne = (np.nan, np.nan)
    for i in range(anzahl):
        a = mix(h, inst.w[i])
        wahl, ohne = wahl_je_datensatz(lam, a, theta, zuschlaege(lage, g, inst.e[i]))
        pcs[i] = np.mean(wahl == 0)
        ersatz += ohne.mean()
        if i == 0:
            kosten, _ = pk_wert(lam, a, theta, zuschlaege(lage, g, inst.e[i]))
            werte = kosten[np.isfinite(kosten[:, 0]), 0]
            spanne = (float(np.quantile(werte, 0.05)), float(np.quantile(werte, 0.95)))
    return Zelle(pcs, ersatz / anzahl, spanne)
