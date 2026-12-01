"""Das Eingabemodell: λ und die drei Bedienraten werden aus je m Beobachtungen geschätzt (Maximum Likelihood).

Ein **Datensatz** ist ein Satz der vier Schätzwerte; er gilt für alle Verteilungen. Quelle j (0 = Ankunft, 1 bis 3 = Stufen) liefert die Zeiten
T_i = E_i / Rate_wahr mit E_i exponentiell mit Mittel 1; der Schätzer ist m / Σ T_i = Rate_wahr · m / Σ E_i. Die Zahlen E_i eines Datensatzes hängen nur an
(Zufalls-Seed, Zweck, Datensatz, Quelle, i): Der Datensatz mit m Beobachtungen steckt vollständig in dem mit 2m Beobachtungen (geschachtelte Daten)."""

import numpy as np

import ema_rng as R

WAHR = np.array([18.0, 12.0, 8.0, 6.0])        # λ je Stunde; Bedienungen je Kraft und Stunde in Einfahrt, Prüfung, Laderampe
QUELLEN_NAMEN = ("Ankunftsrate λ", "Rate Einfahrt", "Rate Prüfung", "Rate Laderampe")
QUELLEN_KURZ = ("λ", "Einfahrt", "Prüfung", "Laderampe")
ZWECK_DATEN = 51                               # vorgerechnete Datensätze (Messung)
ZWECK_ANZEIGE = 56                             # der Datensatz der Primäransicht
BLOCK = 1_000_000                              # höchstens so viele Zufallszahlen je Rechenschritt


def datensatz_starts(seed: int, anzahl: int, d0: int = 0, zweck: int = ZWECK_DATEN, quellen: int = 4):
    """Startzustände je (Datensatz d0 .. d0+anzahl−1, Quelle), Form (anzahl, quellen)."""
    d = np.arange(d0, d0 + anzahl, dtype=np.int64)[:, None]
    return R.strom_start(seed, zweck, d, np.arange(quellen, dtype=np.int64)[None, :])


def exponential_summen(starts, stufen, block: int = BLOCK):
    """Σ_{i < n} E_i je Strom für jede Stufe n aus `stufen` (aufsteigend); Form starts.shape + (len(stufen),). E_i = −ln(1 − u_i)."""
    starts = np.asarray(starts, dtype=np.uint64)
    flach = starts.ravel()
    stufen = [int(n) for n in stufen]
    if any(b <= a for a, b in zip([0] + stufen[:-1], stufen)):
        raise ValueError("stufen muss aufsteigend und positiv sein")
    aus = np.empty((flach.size, len(stufen)))
    summe = np.zeros(flach.size)
    von = 0
    for s, bis in enumerate(stufen):
        schritt = max(1, block // flach.size)
        for a in range(von, bis, schritt):
            j = np.arange(a, min(a + schritt, bis), dtype=np.int64)
            summe += (-np.log1p(-R.uniform_bei(flach[:, None], j[None, :]))).sum(axis=1)
        aus[:, s] = summe
        von = bis
    return aus.reshape(starts.shape + (len(stufen),))


def raten_schaetzen(m, einheits_summen, wahr=WAHR):
    """Maximum-Likelihood-Schätzer m / Σ T_i mit T_i = E_i / wahr, also wahr · m / Σ E_i."""
    return np.asarray(wahr, dtype=np.float64) * np.asarray(m, dtype=np.float64) / np.asarray(einheits_summen, dtype=np.float64)


def datensaetze(seed: int, m: int, anzahl: int, d0: int = 0, zweck: int = ZWECK_DATEN, wahr=WAHR):
    """Geschätzte Raten (anzahl, 4) für die Datensätze d0 .. d0+anzahl−1 mit je m Beobachtungen je Quelle."""
    if m < 2:
        raise ValueError("m muss mindestens 2 sein")
    teile = []
    schritt = 500
    for a in range(0, anzahl, schritt):
        starts = datensatz_starts(seed, min(schritt, anzahl - a), d0 + a, zweck)
        teile.append(raten_schaetzen(m, exponential_summen(starts, [m])[..., 0], wahr))
    return np.concatenate(teile)
