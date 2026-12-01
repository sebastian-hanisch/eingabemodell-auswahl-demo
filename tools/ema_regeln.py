"""Die geprüften Gegenmittel (bei unendlich vielen Läufen), **nur für den Erzeuger** der vorgerechneten Zahlen: drei Regeln mit Posterior-Ziehungen
und eine zweistufige Datenzuteilung. Alle arbeiten mit **Kosten** (kleiner ist besser); die Wahl ist die Variante mit dem kleinsten Kennwert.

Posterior mit Jeffreys-Prior (Dichte ∝ 1/Rate): Bei m exponentiellen Beobachtungen mit Summe S ist die Rate Gamma(m, Rate S)-verteilt, mit S = m / Schätzer
also Rate = Schätzer · G / m mit G ~ Gamma(m, 1)."""

import itertools

import numpy as np

import ema_konstanten as K
import ema_rng as R

ZWECK_POSTERIOR = 53
REGELN = ("eingesetzt", "haeufigste_beste", "median", "quantil95")


def gamma_ziehungen(start, form: float, runden: int = 64) -> np.ndarray:
    """Gamma(form, 1) je Startzustand (Verwerfungsverfahren nach Marsaglia und Tsang, form ≥ 1). Versuch t benutzt die Ausgaben 3t, 3t+1, 3t+2."""
    if form < 1:
        raise ValueError("form muss mindestens 1 sein")
    start = np.asarray(start, dtype=np.uint64)
    flach = start.ravel()
    d = form - 1.0 / 3.0
    c = 1.0 / np.sqrt(9.0 * d)
    aus = np.empty(flach.size)
    offen = np.arange(flach.size)
    for t in range(runden):
        s = flach[offen]
        u1 = np.maximum(R.uniform_bei(s, 3 * t), 1e-12)
        x = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * R.uniform_bei(s, 3 * t + 1))
        u = np.maximum(R.uniform_bei(s, 3 * t + 2), 1e-300)
        v = (1.0 + c * x) ** 3
        gut = v > 0
        log_v = np.log(np.where(gut, v, 1.0))
        gut &= np.log(u) < 0.5 * x * x + d - d * v + d * log_v
        aus[offen[gut]] = d * v[gut]
        offen = offen[~gut]
        if offen.size == 0:
            return aus.reshape(start.shape)
    raise RuntimeError("Gamma-Ziehung nach vielen Versuchen nicht angenommen")


def posterior_ziehungen(schaetzer, m: int, seed: int, datensatz: int, anzahl: int) -> np.ndarray:
    """`anzahl` Ziehungen der vier Raten aus dem Posterior eines Datensatzes, Form (anzahl, 4)."""
    start = R.strom_start(seed, ZWECK_POSTERIOR, m, datensatz, np.arange(anzahl, dtype=np.int64)[:, None], np.arange(4, dtype=np.int64)[None, :])
    return np.asarray(schaetzer, dtype=np.float64) * gamma_ziehungen(start, float(m)) / m


def regel_haeufigste_beste(kosten_ziehungen) -> int:
    """Die Variante, die in den meisten Ziehungen die kleinsten Kosten hat. kosten_ziehungen: (B, k)."""
    f = np.asarray(kosten_ziehungen)
    return int(np.bincount(f.argmin(axis=1), minlength=f.shape[1]).argmax())


def regel_median(kosten_ziehungen) -> int:
    """Kleinster Median der Kosten über die Ziehungen."""
    return int(np.median(np.asarray(kosten_ziehungen), axis=0).argmin())


def regel_quantil(kosten_ziehungen, q: float = 0.95) -> int:
    """Kleinstes q-Quantil der Kosten über die Ziehungen (ein anderes Ziel: Vorsicht gegen teure Fälle)."""
    return int(np.quantile(np.asarray(kosten_ziehungen), q, axis=0).argmin())


# --- Datenzuteilung --------------------------------------------------------------------------------------------------------------------------

def kompositionen(summe: int, teile: int = 4, kleinster: int = 0, groesster: int | None = None) -> np.ndarray:
    """Alle Tupel ganzer Zahlen (je zwischen kleinster und groesster) mit der Summe `summe`."""
    groesster = summe if groesster is None else groesster
    return np.array([c for c in itertools.product(range(kleinster, groesster + 1), repeat=teile) if sum(c) == summe], dtype=np.int64)


def gleiche_zuerst(gitter) -> np.ndarray:
    """Das Gitter so geordnet, dass die gleichmäßigsten Aufteilungen vorn stehen (bei gleichem Zielwert gewinnt dann die gleichmäßigste)."""
    gitter = np.asarray(gitter)
    abstand = ((gitter - gitter.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    return gitter[np.argsort(abstand, kind="stable")]


def fehlentscheidungs_summe(kosten, gradient, anzahlen, delta: float) -> np.ndarray:
    """Zielwert je (Datensatz, Aufteilung): Σ über die Varianten, die im Pilotmodell **mehr als δ** teurer als die dort beste sind, der geschätzten
    Wahrscheinlichkeit, dass sie vor die beste rücken. Lineare Näherung (Delta-Methode) mit Var(ln Rate_j) = 1/n_j: Φ(−Abstand / Streuung).

    kosten: (D, k), gradient: (D, k, 4) = ∂Kosten/∂ln Rate, anzahlen: (A, 4) Beobachtungen je Quelle."""
    kosten = np.atleast_2d(kosten)
    b = kosten.argmin(axis=1)
    zeilen = np.arange(kosten.shape[0])
    abstand = kosten - kosten[zeilen, b][:, None]
    dg = gradient - gradient[zeilen, b][:, None, :]
    var = np.einsum("dkj,aj->dak", dg * dg, 1.0 / np.asarray(anzahlen, dtype=np.float64), optimize=True)
    streuung = np.sqrt(np.maximum(var, 1e-12))
    p = K.Phi(-abstand[:, None, :] / streuung)
    zaehlt = abstand > delta
    zaehlt[zeilen, b] = False
    return (p * zaehlt[:, None, :]).sum(axis=2)


def zuteilen(kosten, gradient, pilot: int, schritt: int, gitter, delta: float, block: int = 500) -> np.ndarray:
    """Für jeden Datensatz die Aufteilung (in Schritten je Quelle) mit dem kleinsten Zielwert; Anzahlen = pilot + schritt · Aufteilung."""
    gitter = gleiche_zuerst(gitter)
    anzahlen = pilot + schritt * gitter
    aus = np.empty((kosten.shape[0], gitter.shape[1]), dtype=np.int64)
    for a in range(0, kosten.shape[0], block):
        ziel = fehlentscheidungs_summe(kosten[a:a + block], gradient[a:a + block], anzahlen, delta)
        aus[a:a + block] = gitter[ziel.argmin(axis=1)]
    return aus
