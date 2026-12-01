"""Exakte Schichtkosten für viele Ratensätze auf einmal: instationäre Markov-Kette, Uniformisierung, im Block gerechnet.

Dasselbe Modell wie `ema_vehikel` (drei Stufen, Plätze 12, 8 und 8, Schicht von 8 h ab leerem Gate, Kosten = Lkw-Stunden + 3 je abgewiesenem Lkw), aber
für B Ketten gleichzeitig mit je eigenen Raten und eigener Besetzung. Der Zustand (n1, n2, n3) liegt als flacher Vektor der Länge 13·9·9 = 1 053 vor;
jede Übergangsart verschiebt ihn um einen festen Abstand, und die Rate ist 0, wo der Übergang nicht möglich ist.

Alle Ketten eines Blocks benutzen dieselbe Uniformisierungsrate L (die größte im Block). Gegenprobe: `ema_vehikel.wahrheit` (Test)."""

import math

import numpy as np

import ema_vehikel as V

DIM = (V.C1 + 1, V.C2 + 1, V.C3 + 1)
ZUSTAENDE = DIM[0] * DIM[1] * DIM[2]
SCHRITT_ANKUNFT = DIM[1] * DIM[2]                  # (n1+1, n2, n3)
SCHRITT_STUFE1 = DIM[1] * DIM[2] - DIM[2]          # (n1−1, n2+1, n3): Abstand rückwärts
SCHRITT_STUFE2 = DIM[2] - 1                        # (n1, n2−1, n3+1): Abstand rückwärts
SCHRITT_STUFE3 = 1                                 # (n1, n2, n3−1): Abstand rückwärts

_N1, _N2, _N3 = (a.ravel() for a in np.meshgrid(*(np.arange(d) for d in DIM), indexing="ij"))
ANZAHL = (_N1 + _N2 + _N3).astype(np.float64)      # Lkw an der Anlage je Zustand
VOLL = np.flatnonzero(_N1 == V.C1)                 # Zustände mit voller Einfahrt


def raten_je_zustand(servers, raten):
    """Übergangsraten je Zustand für B Ketten: (Ankunft, Ende Stufe 1, 2, 3), jede der Form (B, 1053).

    servers: (B, 3) Kräfte je Stufe; raten: (B, 4) = (λ, μ1, μ2, μ3), Raten je Stunde (μ je Kraft). Stufe i bedient min(n_i, s_i, freie Plätze dahinter)."""
    s = np.asarray(servers, dtype=np.int64).reshape(-1, 3)
    r = np.asarray(raten, dtype=np.float64).reshape(-1, 4)
    ankunft = np.where(_N1[None, :] < V.C1, r[:, 0:1], 0.0)
    e1 = np.minimum(np.minimum(_N1[None, :], s[:, 0:1]), V.C2 - _N2[None, :]) * r[:, 1:2]
    e2 = np.minimum(np.minimum(_N2[None, :], s[:, 1:2]), V.C3 - _N3[None, :]) * r[:, 2:3]
    e3 = np.minimum(_N3[None, :], s[:, 2:3]) * r[:, 3:4]
    return ankunft, e1, e2, e3


def uniformisierungsrate(servers, raten) -> float:
    """Eine Rate L, die in allen Ketten des Blocks mindestens so groß ist wie die größte Gesamtrate aus einem Zustand."""
    s = np.asarray(servers, dtype=np.float64).reshape(-1, 3)
    r = np.asarray(raten, dtype=np.float64).reshape(-1, 4)
    return float((r[:, 0] + s[:, 0] * r[:, 1] + s[:, 1] * r[:, 2] + s[:, 2] * r[:, 3]).max())


def poisson_gewichte(L: float, T: float):
    """Gewichte g_i = P(Poisson(L·T) > i)/L: ∫0^T p(t) dt = Σ_i g_i·p(0)·P^i. Abgeschnitten 9 Standardabweichungen über dem Mittel."""
    mittel = L * T
    schritte = int(mittel + 9.0 * math.sqrt(mittel) + 30)
    return V.poisson_tailgewichte(mittel, schritte) / L


def aufenthalt(servers, raten, T: float = V.SCHICHT):
    """Erwartete Aufenthaltszeit je Zustand in [0, T] ab leerem Gate, Form (B, 1053)."""
    ankunft, e1, e2, e3 = raten_je_zustand(servers, raten)
    L = uniformisierungsrate(servers, raten)
    bleib = 1.0 - (ankunft + e1 + e2 + e3) / L
    qa, q1, q2, q3 = ankunft / L, e1 / L, e2 / L, e3 / L
    B = bleib.shape[0]
    p = np.zeros((B, ZUSTAENDE))
    p[:, 0] = 1.0
    neu = np.empty_like(p)
    tmp = np.empty_like(p)
    summe = np.zeros_like(p)
    a, s1, s2, s3 = SCHRITT_ANKUNFT, SCHRITT_STUFE1, SCHRITT_STUFE2, SCHRITT_STUFE3
    for g in poisson_gewichte(L, T):
        np.multiply(p, g, out=tmp)
        summe += tmp
        np.multiply(p, bleib, out=neu)
        np.multiply(p, qa, out=tmp)
        neu[:, a:] += tmp[:, :-a]
        np.multiply(p, q1, out=tmp)
        neu[:, :-s1] += tmp[:, s1:]
        np.multiply(p, q2, out=tmp)
        neu[:, :-s2] += tmp[:, s2:]
        np.multiply(p, q3, out=tmp)
        neu[:, :-s3] += tmp[:, s3:]
        p, neu = neu, p
    return summe


def kosten_block(servers, raten, T: float = V.SCHICHT):
    """Erwartete Schichtkosten für B Ketten (eine je Zeile von servers und raten)."""
    r = np.asarray(raten, dtype=np.float64).reshape(-1, 4)
    zeit = aufenthalt(servers, r, T)
    return zeit @ ANZAHL + V.ABWEISUNG * r[:, 0] * zeit[:, VOLL].sum(axis=1)


def kosten_matrix(verteilungen, raten, block: int = 30):
    """Erwartete Kosten für jeden Ratensatz und jede Verteilung, Form (len(raten), len(verteilungen))."""
    vert = np.asarray(verteilungen, dtype=np.int64)
    r = np.asarray(raten, dtype=np.float64).reshape(-1, 4)
    k, D = vert.shape[0], r.shape[0]
    servers = np.tile(vert, (D, 1))
    alle = np.repeat(r, k, axis=0)
    aus = np.empty(D * k)
    for a in range(0, D * k, block):
        aus[a:a + block] = kosten_block(servers[a:a + block], alle[a:a + block])
    return aus.reshape(D, k)
