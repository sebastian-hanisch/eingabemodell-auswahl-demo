"""Die kleinen Regeln der Auswahl: Grenzwahl, gute Wahl, gleich verteiltes Budget und die Prüfung „sicher“.

**Vorzeichen:** Alle Regeln maximieren Erträge. Aus Kosten werden Erträge nur mit `ema_vehikel.ertrag`. **Gut** heißt streng „weniger als δ hinter der
besten“. Ob die Kosten die wahren oder die unter den geschätzten Raten sind, entscheidet der Aufrufer; dafür gibt es zwei benannte Funktionen."""

import numpy as np

import ema_konstanten as K
import ema_quellen as Q
import ema_rinott as RI
import ema_vehikel as V

BLOCK_BEOBACHTUNGEN = 60_000


def grenzwahl(modell_kosten, zufall=None):
    """Die Wahl bei unendlich vielen Läufen: größter Ertrag (kleinste Kosten) unter den geschätzten Raten. modell_kosten: (..., k).

    Gleiche Werte: Es entscheidet die Zufallszahl `zufall` (gleiche Form); ohne sie die erste Variante."""
    ertrag = V.ertrag(modell_kosten)
    if zufall is None:
        return np.argmax(ertrag, axis=-1)
    return RI.waehle(ertrag, np.asarray(zufall))


def abstand_zur_besten(kosten, wahl):
    """Kosten der Wahl minus kleinste Kosten, zeilenweise. kosten: (D, k) oder (k,), wahl: (D,) oder Zahl."""
    kosten = np.asarray(kosten, dtype=np.float64)
    if kosten.ndim == 1:
        return kosten[np.asarray(wahl)] - kosten.min()
    wahl = np.asarray(wahl)
    return kosten[np.arange(wahl.size), wahl] - kosten.min(axis=1)


def ist_gut(abstand, delta: float):
    """Gut = **weniger als** δ hinter der besten."""
    return np.asarray(abstand) < delta


def gut_gegen_wahrheit(wahre_kosten, wahl, delta: float):
    """Weniger als δ hinter der besten, gemessen an den **wahren** Kosten (k,)."""
    wahre = np.asarray(wahre_kosten, dtype=np.float64)
    return ist_gut(wahre[np.asarray(wahl)] - wahre.min(), delta)


def gut_im_modell(modell_kosten, wahl, delta: float):
    """Weniger als δ hinter der besten **im geschätzten Modell**; modell_kosten: (k,) oder (D, k)."""
    return ist_gut(abstand_zur_besten(modell_kosten, wahl), delta)


def z_bonferroni(k: int, alpha: float = 0.05) -> float:
    """Φ^(−1)(1 − α/(k−1)): einseitig, über k − 1 Vergleiche nach Bonferroni."""
    ziel = 1.0 - alpha / (k - 1)
    return K.loese_steigend(lambda z: float(K.Phi(z)) - ziel, 0.0, 8.0)


def sicher(mittel, varianz, n: int, wahl, z: float):
    """„sicher“: Die gewählte liegt vor **jeder** anderen signifikant, d. h. Ertragsmittel(wahl) − Ertragsmittel(l) > z·√((s²_wahl + s²_l)/n) für alle l ≠ wahl.

    mittel, varianz: (M, k) bei n Läufen je Variante (unabhängige Läufe); wahl: (M,)."""
    mittel, varianz, wahl = np.atleast_2d(mittel), np.atleast_2d(varianz), np.atleast_1d(wahl)
    zeilen = np.arange(wahl.size)
    abstand = mittel[zeilen, wahl][:, None] - mittel
    schranke = z * np.sqrt((varianz[zeilen, wahl][:, None] + varianz) / n)
    besser = abstand > schranke
    besser[zeilen, wahl] = True
    return besser.all(axis=1)


def gleich_verteilt(quelle, M: int, k: int, stufen, wdh0: int = 0, tie_seed: int = 0):
    """Gleich verteiltes Budget: jede Variante bekommt dieselbe Zahl Läufe. Für jede Stufe n (aufsteigend) werden die ersten n Läufe ausgewertet.

    Gibt {n: (wahl (M,), mittel (M, k), varianz (M, k))} zurück; die Stufen sind geschachtelt (dieselben Läufe)."""
    stufen = [int(n) for n in stufen]
    if stufen != sorted(set(stufen)) or stufen[0] < 2:
        raise ValueError("stufen: aufsteigend, mindestens 2")
    wdh = wdh0 + np.arange(M, dtype=np.int64)
    n = 0
    mittel = np.zeros((M, k))
    q = np.zeros((M, k))                          # Summe der quadrierten Abweichungen (Welford, blockweise)
    aus = {}
    u = RI.gleichstand_zahlen(tie_seed, wdh, k)
    schritt = max(1, BLOCK_BEOBACHTUNGEN // (M * k))
    for stufe in stufen:
        while n < stufe:
            neu = min(schritt, stufe - n)
            x = Q.block(quelle, wdh, k, n, neu)
            m_neu = x.mean(axis=2)
            q_neu = ((x - m_neu[:, :, None]) ** 2).sum(axis=2)
            d = m_neu - mittel
            q += q_neu + d * d * n * neu / (n + neu)
            mittel += d * neu / (n + neu)
            n += neu
        aus[stufe] = (RI.waehle(mittel, u), mittel.copy(), q / (n - 1))
    return aus
