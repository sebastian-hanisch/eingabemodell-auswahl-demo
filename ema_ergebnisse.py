"""Die vorgerechneten Ergebnisse (data/ema_daten.json, Erzeuger tools/ema_make_data.py) laden und auszählen. Hier wird nichts simuliert.

Gespeichert ist je Datensatz nur die **gewählte Verteilung** (ein Zeichen je Datensatz) und bei echten Verfahren, ob die Wahl im geschätzten Modell
weniger als 2 bzw. 5 hinter der dort besten liegt. Quoten entstehen hier durch Auszählen gegen die exakten wahren Kosten."""

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import ema_auswahl as AW
import ema_daten as D
import ema_kette as KE
import ema_vehikel as V

PFAD = Path(__file__).resolve().parent / "data" / "ema_daten.json"
ZEICHEN = "0123456789abcde"
K = 15


def kodieren(wahlen) -> str:
    return "".join(ZEICHEN[int(w)] for w in np.asarray(wahlen).ravel())


def dekodieren(text: str) -> np.ndarray:
    return np.array([ZEICHEN.index(z) for z in text], dtype=np.int64)


def bits(flags) -> str:
    return "".join("1" if f else "0" for f in np.asarray(flags).ravel())


def aus_bits(text: str) -> np.ndarray:
    return np.array([z == "1" for z in text])


def pruefsumme(werte: dict) -> str:
    return hashlib.sha256(json.dumps(werte, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def laden() -> dict:
    return json.loads(PFAD.read_text(encoding="utf-8"))


def werte() -> dict:
    return laden()["werte"]


@lru_cache(maxsize=1)
def verteilungen():
    return tuple(V.verteilungen(K))


def namen():
    return [V.name(s) for s in verteilungen()]


@lru_cache(maxsize=1)
def wahre_kosten() -> np.ndarray:
    """Exakte erwartete Schichtkosten der 15 Verteilungen unter den wahren Raten (live gerechnet, rund 0,1 s)."""
    aus = KE.kosten_matrix(verteilungen(), D.WAHR[None, :])[0]
    aus.setflags(write=False)
    return aus


def beste() -> int:
    return int(np.argmin(wahre_kosten()))


@dataclass(frozen=True)
class Quote:
    wert: float
    anzahl: int

    @property
    def se(self) -> float:
        return float(np.sqrt(self.wert * (1.0 - self.wert) / self.anzahl))


def treffer(wahl, delta) -> np.ndarray:
    """Je Datensatz: Wahl **wahr** weniger als δ hinter der besten? delta=None: die beste selbst (PCS)."""
    wahl = np.asarray(wahl)
    if delta is None:
        return wahl == beste()
    return AW.gut_gegen_wahrheit(wahre_kosten(), wahl, delta)


def quote(wahl, delta) -> Quote:
    t = treffer(wahl, delta)
    return Quote(float(t.mean()), int(t.size))


# --- Grenzfall (unendlich viele Läufe) ------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=16)
def grenz_wahlen(m: int) -> np.ndarray:
    aus = dekodieren(werte()["grenze"][str(m)])
    aus.setflags(write=False)
    return aus


def grenz_quote(m: int, delta, anzahl: int | None = None) -> Quote:
    """Trefferquote bei unendlich vielen Läufen über alle vorgerechneten Datensätze (oder die ersten `anzahl`)."""
    w = grenz_wahlen(m)
    return quote(w if anzahl is None else w[:anzahl], delta)


@dataclass(frozen=True)
class Mehrkosten:
    anteile: tuple          # Anteil je Verteilung, nach wahren Kosten aufsteigend: ((Name, Mehrkosten, Anteil), ...)
    mittel: float           # mittlere Mehrkosten
    mittel_prozent: float
    se_prozent: float
    anteil_weit: float      # Anteil der Datensätze, deren Wahl mindestens `schwelle` teurer ist
    schwelle: float         # kleinste Mehrkosten der viertbesten Verteilung
    anzahl: int


@lru_cache(maxsize=16)
def mehrkosten(m: int) -> Mehrkosten:
    w = grenz_wahlen(m)
    wahr = wahre_kosten()
    extra = wahr - wahr.min()
    je = extra[w]
    ordnung = np.argsort(extra)
    schwelle = float(extra[ordnung[3]])
    haeufig = np.bincount(w, minlength=K) / w.size
    anteile = tuple((namen()[i], float(extra[i]), float(haeufig[i])) for i in ordnung)
    return Mehrkosten(anteile, float(je.mean()), float(100 * je.mean() / wahr.min()),
                      float(100 * je.std(ddof=1) / np.sqrt(w.size) / wahr.min()), float(np.mean(je >= schwelle - 1e-9)), schwelle, int(w.size))


# --- echte Verfahren ---------------------------------------------------------------------------------------------------------------------------

ECHTE_M = (100, 500)


def verfahren_schluessel(m: int):
    """Vorgerechnete Verfahren für m, in Anzeigereihenfolge: ('fest', n) und ('kn', δ_KN)."""
    zellen = werte()["echt"].get(str(m), {})
    fest = sorted(int(n) for n in zellen.get("fest", {}))
    kn = sorted((int(d) for d in zellen.get("kn", {})), reverse=True)
    return [("fest", n) for n in fest] + [("kn", d) for d in kn]


def echte_zelle(m: int, art: str, wert: int):
    """Die vorgerechnete Zelle oder None, wenn (m, Verfahren) nicht gemessen ist."""
    return werte()["echt"].get(str(m), {}).get(art, {}).get(str(wert))


@dataclass(frozen=True)
class EchtErgebnis:
    art: str
    wert: int
    quote: Quote                  # gegen die Wahrheit
    grenze: Quote                 # Grenzfall auf denselben Datensätzen
    differenz: float              # quote − grenze, gepaart
    se_differenz: float
    laeufe: float                 # Läufe über alle Verteilungen (Mittel)


def echt(m: int, art: str, wert: int, delta) -> EchtErgebnis | None:
    z = echte_zelle(m, art, wert)
    if z is None:
        return None
    w = dekodieren(z["wahl"])
    t = treffer(w, delta).astype(float)
    tg = treffer(grenz_wahlen(m)[: w.size], delta).astype(float)
    diff = t - tg
    return EchtErgebnis(art, wert, quote(w, delta), quote(grenz_wahlen(m)[: w.size], delta), float(diff.mean()),
                        float(diff.std(ddof=1) / np.sqrt(w.size)), float(z["laeufe"]))


@dataclass(frozen=True)
class Modellvergleich:
    im_modell: float              # Anteil weniger als δ hinter der besten im geschätzten Modell
    wahr: float                   # Anteil weniger als δ hinter der wahren besten
    se_differenz: float           # gepaart
    sicher: float | None          # Anteil „sicher“ (nur gleich verteiltes Budget)
    sicher_nicht_beste: float | None
    sicher_nicht_gut: float | None
    anzahl: int


def modellvergleich(m: int, art: str, wert: int, delta: int) -> Modellvergleich | None:
    z = echte_zelle(m, art, wert)
    if z is None:
        return None
    w = dekodieren(z["wahl"])
    modell = aus_bits(z[f"modell_gut{delta}"])
    wahr = treffer(w, delta)
    diff = modell.astype(float) - wahr.astype(float)
    sicher = sf = sg = None
    if art == "fest":
        s = aus_bits(z["sicher"])
        sicher = float(s.mean())
        sf = float(np.mean(s & (w != beste())))
        sg = float(np.mean(s & ~wahr))
    return Modellvergleich(float(modell.mean()), float(wahr.mean()), float(diff.std(ddof=1) / np.sqrt(w.size)), sicher, sf, sg, int(w.size))


@dataclass(frozen=True)
class Reihenschritt:
    gewinn: float                 # Quote beim größten minus Quote beim kleinsten Aufwand, auf den gemeinsamen Datensätzen (Anteil)
    se: float                     # gepaarter Standardfehler davon
    anzahl: int                   # gemeinsame Datensätze


def reihen_schritt(m: int, art: str, delta) -> Reihenschritt | None:
    """Größter gegen kleinsten gemessenen Aufwand einer Reihe (gleich verteilt oder KN), gepaart auf den Datensätzen, die beide haben (die
    ersten Datensätze, in derselben Reihenfolge). None, wenn die Reihe weniger als zwei Punkte hat."""
    zellen = [(echte_zelle(m, a, w)["laeufe"], w) for a, w in verfahren_schluessel(m) if a == art]
    if len(zellen) < 2:
        return None
    klein, gross = min(zellen)[1], max(zellen)[1]
    wahlen = [dekodieren(echte_zelle(m, art, w)["wahl"]) for w in (klein, gross)]
    n = min(w.size for w in wahlen)
    diff = treffer(wahlen[1][:n], delta).astype(float) - treffer(wahlen[0][:n], delta).astype(float)
    return Reihenschritt(float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(n)), int(n))


def ersatz_abweichung(m: int, kennzahl: str) -> float:
    """Exakte Grenzquote minus Quote des Ersatzmodells mit eingesetzten Schätzwerten, in Prozentpunkten (dieselben 4 000 Datensätze).
    kennzahl: "pcs", "pgs2" oder "pgs5"."""
    delta = {"pcs": None, "pgs2": 2, "pgs5": 5}[kennzahl]
    return 100.0 * (grenz_quote(m, delta).wert - regeln(m)["eingesetzt"][kennzahl][0])


# --- Quellen, Zuteilung, Regeln ------------------------------------------------------------------------------------------------------------------

def quellen_quoten(m: int, delta) -> list:
    """Je Quelle die Quote bei unendlich vielen Läufen, wenn **nur** diese Rate geschätzt ist (die anderen wahr)."""
    return [quote(dekodieren(werte()["quellen"][str(m)][str(j)]), delta) for j in range(4)]


ZUTEILUNG_M = (100, 500, 2000)


def zuteilung(m: int) -> dict | None:
    return werte()["zuteilung"].get(str(m))


def regeln(m: int) -> dict:
    return werte()["regeln"][str(m)]


def familie_regeln() -> dict:
    return werte()["familie_regeln"]


def meta_pruefung() -> dict:
    return werte()["meta_pruefung"]
