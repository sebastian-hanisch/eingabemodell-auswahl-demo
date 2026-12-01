"""Ersatzmodell (Metamodell) der exakten Schichtkosten, **nur für den Erzeuger** der vorgerechneten Zahlen, nie für die App.

Warum: Die Regeln mit Posterior-Ziehungen (1 000 je Datensatz) und die Datenzuteilung brauchen Millionen Kostenwerte; exakt wäre das nicht bezahlbar.
Je Verteilung ein Polynom vom Gesamtgrad ≤ 8 in z_j = ln(Rate_j / wahre Rate_j) / 0,45, kleinste Quadrate auf ln Kosten.
Die Entwurfspunkte sind exakt gerechnet (eigener Zufalls-Seed); geprüft wird gegen die exakten Grenzfälle der Messdatensätze (nicht im Entwurf)."""

import itertools

import numpy as np

import ema_daten as D
import ema_rng as R

GRAD = 8
SKALA = 0.45
EXPONENTEN = np.array([e for e in itertools.product(range(GRAD + 1), repeat=4) if sum(e) <= GRAD])
ENTWURF_STREUUNGEN = (0.07, 0.15, 0.28)       # Standardabweichung der ln-Raten, reihum je Punkt
ZWECK_ENTWURF = 57


def entwurfspunkte(seed: int, anzahl: int) -> np.ndarray:
    """Raten (anzahl, 4): wahre Rate · exp(s · Normalzahl) mit s reihum aus ENTWURF_STREUUNGEN."""
    start = R.strom_start(seed, ZWECK_ENTWURF, np.arange(anzahl, dtype=np.int64))
    z = R.normal_bei(start[:, None], np.arange(4)[None, :])
    s = np.array(ENTWURF_STREUUNGEN)[np.arange(anzahl) % len(ENTWURF_STREUUNGEN)]
    return D.WAHR * np.exp(s[:, None] * z)


def merkmale(raten) -> np.ndarray:
    """Alle Monome z1^a · z2^b · z3^c · z4^d mit a+b+c+d ≤ 8, Form (n, 495)."""
    z = np.log(np.atleast_2d(raten) / D.WAHR) / SKALA
    potenzen = np.ones((z.shape[0], 4, GRAD + 1))
    for p in range(1, GRAD + 1):
        potenzen[:, :, p] = potenzen[:, :, p - 1] * z
    f = potenzen[:, 0, EXPONENTEN[:, 0]]
    for j in range(1, 4):
        f = f * potenzen[:, j, EXPONENTEN[:, j]]
    return f


def anpassen(raten, kosten) -> np.ndarray:
    """Koeffizienten (495, k) per kleinsten Quadraten auf ln Kosten."""
    return np.linalg.lstsq(merkmale(raten), np.log(kosten), rcond=None)[0]


def vorhersage(raten, koeff, block: int = 20_000) -> np.ndarray:
    raten = np.atleast_2d(raten)
    aus = np.empty((raten.shape[0], koeff.shape[1]))
    for a in range(0, raten.shape[0], block):
        aus[a:a + block] = np.exp(merkmale(raten[a:a + block]) @ koeff)
    return aus


def gradienten(raten, koeff, h: float = 1e-5) -> np.ndarray:
    """∂ Kosten / ∂ ln Rate_j, Form (D, k, 4), per zentraler Differenz."""
    raten = np.atleast_2d(raten)
    g = np.empty((raten.shape[0], koeff.shape[1], 4))
    for j in range(4):
        auf, ab = raten.copy(), raten.copy()
        auf[:, j] *= np.exp(h)
        ab[:, j] *= np.exp(-h)
        g[:, :, j] = (vorhersage(auf, koeff) - vorhersage(ab, koeff)) / (2.0 * h)
    return g
