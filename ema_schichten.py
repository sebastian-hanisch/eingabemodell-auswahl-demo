"""Frisch simulierte Schichten unter vorgegebenen (geschätzten) Raten: jede Schicht hat einen eigenen Zufallsstrom und eigene Raten.

Dasselbe Modell und dieselbe Regel je Ereignis wie `ema_vehikel.simuliere` (Uniformisierung); anders ist nur die Zufallsführung: Schritt k einer Schicht
benutzt die Ausgaben 2k (Wartezeit) und 2k+1 (Ereignisart) ihres eigenen Stroms. Damit hängt eine Schicht nur an (Besetzung, Raten, Startzustand) und
nicht daran, welche Schichten gleichzeitig gerechnet werden. Gegenprobe: `ema_vehikel.simuliere_langsam` mit demselben Startzustand (Test).

`SchichtQuelle` ist die Beobachtungsquelle für die Auswahlverfahren (Schnittstelle von `ema_quellen`): Sie liefert **Erträge** (minus Kosten)."""

import numpy as np

import ema_rng as R
import ema_vehikel as V

ZWECK_SCHICHT = 52
BLOCK = 8192


_G = np.uint64(0x9E3779B97F4A7C15)
_A = np.uint64(0xBF58476D1CE4E5B9)
_B = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = (np.uint64(v) for v in (30, 27, 31, 11))


def naechste_gleichverteilte(zustand):
    """Ein Schritt SplitMix64 je Strom: rückt `zustand` (uint64, wird verändert) um G weiter und gibt die Gleichverteilte in [0, 1) zurück.

    Dieselbe Folge wie `ema_rng.uniform_bei(start, j)` für j = 0, 1, 2, … (Test)."""
    with np.errstate(over="ignore"):
        zustand += _G
        z = zustand >> _S30
        z ^= zustand
        z *= _A
        z ^= z >> _S27
        z *= _B
        z ^= z >> _S31
    z >>= _S11
    return z.astype(np.float64) * (2.0 ** -53)


def ereignis(n1, n2, n3, u, lam, s, raten_mu, grenzen, gilt):
    """Ein Ereignis der Uniformisierung für viele Schichten: u (schon mit L multipliziert) entscheidet über Ankunft, Bedienende oder Scheinereignis.

    Gibt (Ankunft angenommen, abgewiesen, Ende Stufe 1, Ende Stufe 2, Ende Stufe 3) als boolesche Felder zurück; `grenzen` = (λ + s1·μ1, … + s2·μ2)."""
    s1, s2, s3 = s
    m1, m2, m3 = raten_mu
    g1, g2 = grenzen
    an = gilt & (u < lam)
    e1 = gilt & (u >= lam) & (u < lam + np.minimum(np.minimum(n1, s1), V.C2 - n2) * m1)
    e2 = gilt & (u >= g1) & (u < g1 + np.minimum(np.minimum(n2, s2), V.C3 - n3) * m2)
    e3 = gilt & (u >= g2) & (u < g2 + np.minimum(n3, s3) * m3)
    voll = an & (n1 >= V.C1)
    return an & ~voll, voll, e1, e2, e3


def _block(servers, raten, start, T):
    anzahl = start.size
    ids = np.arange(anzahl)
    s1, s2, s3 = (servers[:, i].copy() for i in range(3))
    lam, m1, m2, m3 = (raten[:, i].copy() for i in range(4))
    g1 = lam + s1 * m1
    g2 = g1 + s2 * m2
    L = lam + s1 * m1 + s2 * m2 + s3 * m3
    n1 = np.zeros(anzahl, dtype=np.int64)
    n2 = np.zeros(anzahl, dtype=np.int64)
    n3 = np.zeros(anzahl, dtype=np.int64)
    t = np.zeros(anzahl)
    stunden = np.zeros(anzahl)
    abgewiesen = np.zeros(anzahl, dtype=np.int64)
    kosten = np.zeros(anzahl)
    k = 0
    zustand = start.copy()                        # Stromzustand: start + (Ausgaben bisher)·G
    while ids.size:
        dt = -np.log1p(-naechste_gleichverteilte(zustand)) / L
        stunden += (n1 + n2 + n3) * np.clip(T - t, 0.0, dt)       # beendete, noch nicht entfernte Schichten zählen nichts mehr
        t += dt
        gilt = t < T
        u = naechste_gleichverteilte(zustand) * L
        an, voll, e1, e2, e3 = ereignis(n1, n2, n3, u, lam, (s1, s2, s3), (m1, m2, m3), (g1, g2), gilt)
        abgewiesen += voll
        n1 += an.view(np.int8) - e1.view(np.int8)
        n2 += e1.view(np.int8) - e2.view(np.int8)
        n3 += e2.view(np.int8) - e3.view(np.int8)
        k += 1
        if k % 16 == 0 or not gilt.any():
            ende = ~gilt
            if ende.sum() > 0.08 * ids.size or ende.all():
                kosten[ids[ende]] = stunden[ende] + V.ABWEISUNG * abgewiesen[ende]
                ids, n1, n2, n3, t, stunden, abgewiesen, zustand, L, lam, m1, m2, m3, g1, g2, s1, s2, s3 = (
                    a[gilt] for a in (ids, n1, n2, n3, t, stunden, abgewiesen, zustand, L, lam, m1, m2, m3, g1, g2, s1, s2, s3))
    return kosten


def simuliere_je_strom(servers, raten, start, T: float = V.SCHICHT, block: int = BLOCK):
    """Kosten je Schicht. servers: (3,) oder (n, 3); raten: (4,) oder (n, 4) = (λ, μ1, μ2, μ3); start: (n,) SplitMix64-Startzustände."""
    start = np.atleast_1d(np.asarray(start, dtype=np.uint64)).ravel()
    n = start.size
    servers = np.broadcast_to(np.asarray(servers, dtype=np.int64), (n, 3))
    raten = np.broadcast_to(np.asarray(raten, dtype=np.float64), (n, 4))
    aus = np.empty(n)
    for a in range(0, n, block):
        # Schichten, deren Ende schon überschritten ist, werden erst beim Verdichten entfernt; bis dahin ändern sie nichts (gilt = False).
        aus[a:a + block] = _block(servers[a:a + block], raten[a:a + block], start[a:a + block], T)
    return aus


class SchichtQuelle:
    """Beobachtungsquelle für die Auswahlverfahren: Wiederholung w = Datensatz w mit den Raten `raten[w]`, Variante i = Verteilung `verteilungen[i]`.

    Beobachtung j der Variante i im Datensatz w ist eine feste Funktion von (Zufalls-Seed, Zweck, Zusatzschlüssel, w + versatz, i, j) und den Raten."""

    def __init__(self, raten, verteilungen, seed: int, schluessel: int = 0, versatz: int = 0, zweck: int = ZWECK_SCHICHT):
        self.raten = np.atleast_2d(np.asarray(raten, dtype=np.float64))
        self.vert = np.asarray(verteilungen, dtype=np.int64)
        self.k = self.vert.shape[0]
        self.seed, self.zweck, self.schluessel, self.versatz = int(seed), int(zweck), int(schluessel), int(versatz)
        self.gezogen = 0                          # simulierte Schichten (auch im Voraus gezogene)

    def starts(self, wdh, var):
        return R.strom_start(self.seed, self.zweck, self.schluessel, np.asarray(wdh) + self.versatz, var)

    def beobachtungen(self, wdh: int, var, j) -> np.ndarray:
        """Erträge der Beobachtungen j (Feld) der Variante var im Datensatz wdh."""
        var, j = np.broadcast_arrays(np.asarray(var), np.asarray(j))
        return self.aus_start(self.starts(wdh, var), var, j, np.full(var.shape, wdh))

    def aus_start(self, start, var, j, wdh=None):
        if wdh is None:
            raise ValueError("die Schichtquelle braucht den Datensatz (wdh)")
        start, var, j, wdh = np.broadcast_arrays(np.asarray(start, dtype=np.uint64), np.asarray(var), np.asarray(j), np.asarray(wdh))
        je_schicht = R.strom_start(start, j)
        kosten = simuliere_je_strom(self.vert[var.ravel()], self.raten[wdh.ravel()], je_schicht.ravel())
        self.gezogen += kosten.size
        return V.ertrag(kosten).reshape(start.shape)


class VorratsQuelle:
    """Wie `SchichtQuelle`, für **einen** Datensatz: simuliert je Variante in Stücken von `stueck` Beobachtungen im Voraus und merkt sie sich.

    Die Werte sind dieselben (Beobachtung j ist eine feste Funktion ihres Schlüssels); nur die Zahl der Aufrufe der Simulation sinkt, und damit die
    Rechenzeit eines einzelnen Laufs in der App."""

    def __init__(self, quelle: SchichtQuelle, stueck: int = 192):
        self.quelle, self.k, self.stueck = quelle, quelle.k, int(stueck)
        self.vorrat = [np.empty(0) for _ in range(quelle.k)]

    def starts(self, wdh, var):
        return self.quelle.starts(wdh, var)

    def aus_start(self, start, var, j, wdh=None):
        if wdh is None or np.unique(wdh).size != 1:
            raise ValueError("die Vorratsquelle bedient genau einen Datensatz")
        var, j = np.broadcast_arrays(np.asarray(var), np.asarray(j))
        d = int(np.asarray(wdh).flat[0])
        brauch = np.zeros(self.k, dtype=np.int64)
        np.maximum.at(brauch, var.ravel(), j.ravel() + 1)
        teile_v, teile_j = [], []
        for v in range(self.k):
            if brauch[v] > self.vorrat[v].size:
                ziel = -(-int(brauch[v]) // self.stueck) * self.stueck
                neu = np.arange(self.vorrat[v].size, ziel, dtype=np.int64)
                teile_v.append(np.full(neu.size, v))
                teile_j.append(neu)
        if teile_v:
            alle_v, alle_j = np.concatenate(teile_v), np.concatenate(teile_j)
            werte = self.quelle.beobachtungen(d, alle_v, alle_j)
            for v in np.unique(alle_v):
                self.vorrat[v] = np.concatenate([self.vorrat[v], werte[alle_v == v]])
        aus = np.empty(var.shape)
        for v in np.unique(var):
            maske = var == v
            aus[maske] = self.vorrat[v][j[maske]]
        return aus
