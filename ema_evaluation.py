"""Auswertung: die Rechnungen der Primäransicht und der Experimente, die live laufen, und die Verdikte als reine Funktionen (Art, Text)."""

from dataclasses import dataclass

import numpy as np

import ema_auswahl as AW
import ema_constants as C
import ema_daten as D
import ema_ergebnisse as E
import ema_family as F
import ema_kette as KE
import ema_kn as KN
import ema_schichten as S
import ema_vehikel as V
from ema_format import anteil, ganz, zahl

ZWECK_LIVE = 59                 # frische Schichten der Einzelläufe in der App


# --- Primäransicht ------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Datensatz:
    m: int
    seed: int
    raten: np.ndarray           # geschätzt (λ, μ1, μ2, μ3)
    modell: np.ndarray          # exakte Kosten der 15 Verteilungen unter den geschätzten Raten
    wahl: int                   # Grenzwahl (unendlich viele Läufe)
    abstand_wahr: float         # wahre Mehrkosten der Grenzwahl gegen die wahr beste


def datensatz(m: int, seed: int) -> Datensatz:
    """Ein Datensatz mit m Beobachtungen je Quelle und seine Grenzwahl (15 exakte Ketten)."""
    raten = D.datensaetze(seed, m, 1, 0, D.ZWECK_ANZEIGE)[0]
    modell = KE.kosten_matrix(E.verteilungen(), raten[None, :])[0]
    wahl = int(AW.grenzwahl(modell))
    wahr = E.wahre_kosten()
    return Datensatz(m, seed, raten, modell, wahl, float(wahr[wahl] - wahr.min()))


@dataclass(frozen=True)
class Einzellauf:
    art: str
    wert: int
    wahl: int
    laeufe: int                 # über alle Verteilungen
    sicher: bool | None         # nur beim gleich verteilten Budget
    mittel: np.ndarray          # Kostenmittel je Verteilung aus den Läufen (KN: nan, sobald ausgeschieden)
    gleich_grenzwahl: bool
    abstand_modell: float       # Mehrkosten der Wahl im geschätzten Modell gegen die dort beste
    abstand_wahr: float


def einzellauf(ds_raten, ds_modell, m: int, seed: int, art: str, wert_: int) -> Einzellauf:
    """Eine Auswahl auf frisch simulierten Schichten unter den geschätzten Raten: gleich verteilt (n je Verteilung) oder KN (δ_KN, n0 = 20)."""
    q = S.SchichtQuelle(np.asarray(ds_raten)[None, :], E.verteilungen(), seed=seed, schluessel=m, zweck=ZWECK_LIVE)
    sich = None
    if art == "fest":
        wahlen, mittel, var = AW.gleich_verteilt(q, 1, E.K, [int(wert_)], tie_seed=seed)[int(wert_)]
        wahl = int(wahlen[0])
        laeufe = E.K * int(wert_)
        sich = bool(AW.sicher(mittel, var, int(wert_), wahlen, AW.z_bonferroni(E.K))[0])
        kosten_mittel = -mittel[0]
    else:
        erg = KN.kn(S.VorratsQuelle(q, 256), 1, E.K, float(wert_), C.KN_N0, tie_seed=seed, spur=True)
        wahl = int(erg.wahl[0])
        laeufe = int(erg.laeufe[0])
        kosten_mittel = -erg.spur[-1]["mittel"]
    wahr = E.wahre_kosten()
    modell = np.asarray(ds_modell)
    return Einzellauf(art, int(wert_), wahl, laeufe, sich, kosten_mittel, wahl == int(np.argmin(modell)),
                      float(modell[wahl] - modell.min()), float(wahr[wahl] - wahr.min()))


# --- Experiment 3: eine Rate verschieben ----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Verschiebung:
    quelle: int
    prozent: int
    rate: float
    modell: np.ndarray
    wahl: int
    vorsprung: float            # Abstand zur Zweitbesten im verschobenen Modell
    abstand_wahr: float


def verschiebung(quelle: int, prozent: int) -> Verschiebung:
    """Nur eine Rate liegt um `prozent` % neben der Wahrheit, die drei anderen sind richtig: Grenzwahl exakt (15 Ketten)."""
    raten = D.WAHR.copy()
    raten[quelle] *= 1.0 + prozent / 100.0
    modell = KE.kosten_matrix(E.verteilungen(), raten[None, :])[0]
    wahl = int(AW.grenzwahl(modell))
    sortiert = np.sort(modell)
    wahr = E.wahre_kosten()
    return Verschiebung(quelle, int(prozent), float(raten[quelle]), modell, wahl, float(sortiert[1] - sortiert[0]), float(wahr[wahl] - wahr.min()))


# --- Experiment 5 --------------------------------------------------------------------------------------------------------------------------------

def familie(seed: int, h: float, abstand: float, m: int, lage: str):
    """400 Instanzen × 2 000 Datensätze: (Instanzen, Zelle)."""
    inst = F.instanzen(seed, C.E5_INSTANZEN)
    lam, theta = F.datensaetze(seed, m, C.E5_DATENSAETZE)
    return inst, F.zelle(inst, lam, theta, h, abstand, lage)


# --- Verdikte -------------------------------------------------------------------------------------------------------------------------------------

def _punkte(x: float, stellen: int = 1) -> str:
    """Änderung in Prozentpunkten mit Vorzeichen."""
    s = zahl(abs(x), stellen)
    if float(s.replace(",", ".")) == 0.0:
        return "0,0 Punkte" if stellen == 1 else f"{s} Punkte"
    return ("+" if x > 0 else "−") + s + " Punkte"


def verdict_datensatz(name: str, ist_beste: bool, abstand: float, anteil_teurer: float, delta: float):
    """Ein einzelner Datensatz: Die Grenzwahl ist richtig oder falsch."""
    nachsatz = " Für einen einzelnen Datensatz ist das richtig oder falsch; Trefferquoten gelten über viele Datensätze."
    if ist_beste:
        return "success", (f"Bei diesem Datensatz wählen unendlich viele Läufe die wahr beste Verteilung **{name}**." + nachsatz)
    if abstand < delta:
        return "info", (f"Bei diesem Datensatz wählen unendlich viele Läufe **{name}**: nicht die beste, aber wahr nur {zahl(abstand, 3)} teurer, "
                        f"also weniger als δ = {zahl(delta, 0)}." + nachsatz)
    return "warning", (f"Bei diesem Datensatz wählen unendlich viele Läufe **{name}**: wahr {zahl(abstand)} teurer als die beste "
                       f"({zahl(anteil_teurer, 1)} % mehr), also nicht weniger als δ = {zahl(delta, 0)}." + nachsatz)


def verdict_grenze(m: int, delta: int, quote: float):
    satz = (f"Mit {ganz(m)} Beobachtungen je Quelle: Mit unendlich vielen Läufen und eingesetzten Schätzwerten liegt die Quote PGS({delta}) über "
            f"viele Datensätze bei **{anteil(quote)}** (nur Parameterfehler, Verteilungsform richtig).")
    if quote >= C.MARKE_KAUM:
        return "success", satz + " Bei diesem Ziel stört das Eingabemodell kaum."
    return "info", satz


def verdict_endlich(label: str, punkt, reihe, schritt=None):
    """Zweiter Satz zu endlich vielen Läufen. punkt: EchtErgebnis oder None; reihe: alle gemessenen Punkte derselben Reihe, nach Läufen sortiert;
    schritt: größter gegen kleinsten Aufwand der Reihe auf den gemeinsamen Datensätzen (ergebnisse.Reihenschritt) oder None."""
    if punkt is None:
        return "info", "Mit endlich vielen Läufen hier nicht gemessen."
    satz = (f"Gemessen mit {label}: **{anteil(punkt.quote.wert)}** ({ganz(punkt.quote.anzahl)} Datensätze; die Grenze auf denselben Datensätzen: "
            f"{anteil(punkt.grenze.wert)}).")
    if punkt.differenz > 0:
        return "warning", (satz + f" Hier liegt die gemessene Quote über der Grenze (Differenz {_punkte(100 * punkt.differenz)} ± "
                           f"{zahl(100 * punkt.se_differenz, 1)}).")
    darueber = [p for p in reihe if p.differenz > 0]
    if darueber:
        p = max(darueber, key=lambda x: x.differenz)
        return "warning", (satz + f" Ein anderer Punkt derselben Reihe liegt aber über seiner Grenze (Differenz {_punkte(100 * p.differenz)} ± "
                           f"{zahl(100 * p.se_differenz, 1)}).")
    if reihe and all(p.differenz == 0 for p in reihe):
        return "info", satz + " In dieser Reihe liegt die Quote bei jedem gemessenen Aufwand genau an der Grenze auf denselben Datensätzen."
    if len(reihe) >= 2 and -reihe[-1].differenz < -reihe[0].differenz:
        satz += (" Beim größten Aufwand lag diese Reihe näher an der Grenze derselben Datensätze als beim kleinsten; kein gemessener Punkt lag "
                 "darüber.")
        abstaende = [-p.differenz for p in reihe]
        if any(b > a + 1e-12 for a, b in zip(abstaende, abstaende[1:])):
            satz += " Nicht jeder Schritt zu mehr Läufen brachte sie näher heran."
        if schritt is not None:
            werte = (f"{_punkte(100 * schritt.gewinn)} ± {zahl(100 * schritt.se, 1)} auf den {ganz(schritt.anzahl)} gemeinsamen Datensätzen")
            if schritt.gewinn > 0 and schritt.gewinn >= C.SE_FAKTOR * schritt.se:
                satz += f" Größter gegen kleinsten Aufwand: {werte}, gesichert (mindestens 3 Standardfehler)."
            else:
                satz += f" Größter gegen kleinsten Aufwand: {werte}; dieser Unterschied ist **nicht** gesichert (weniger als 3 Standardfehler)."
        return "info", satz
    return "info", satz + (" In dieser Reihe liegt kein Punkt über der Grenze; der größte Aufwand liegt hier nicht näher an der Grenze derselben "
                           "Datensätze als der kleinste.")


def verdict_modell(vergleich, delta: int):
    """Experiment 2: im geschätzten Modell richtig gegen wahr richtig (Anteile weniger als δ hinter der jeweils besten)."""
    if vergleich is None:
        return "info", "Diese Zelle ist nicht gemessen."
    a, b, se = vergleich.im_modell, vergleich.wahr, vergleich.se_differenz
    if a - b > 0 and a - b >= C.SE_FAKTOR * se:
        art, text = "warning", f"Im geschätzten Modell liegt die Wahl in {anteil(a)} weniger als {delta} hinter der besten, gegen die Wahrheit nur in {anteil(b)}."
    elif b - a > 0 and b - a >= C.SE_FAKTOR * se:
        art, text = "info", (f"Hier liegt die Wahl schon im geschätzten Modell nur in {anteil(a)} weniger als {delta} hinter der besten; gegen die Wahrheit sind es "
                             f"{anteil(b)}, also mehr.")
    else:
        art, text = "info", f"Hier ist zwischen Modell ({anteil(a)}) und Wahrheit ({anteil(b)}) kein Unterschied gesichert."
    if vergleich.sicher is not None:
        text += f" „Sicher“ und wahr nicht weniger als {delta} hinter der besten: {anteil(vergleich.sicher_nicht_gut)} aller Datensätze."
    return art, text


def verdict_sicher(sicher_flag: bool, ist_beste: bool, abstand: float, delta: int):
    """Die „sicher“-Prüfung des einen Laufs in der App."""
    if not sicher_flag:
        return "info", "Dieser eine Lauf ist **nicht** „sicher“: Die gewählte liegt nicht vor jeder anderen signifikant."
    if ist_beste:
        return "success", "Dieser eine Lauf ist „sicher“, und die Wahl ist wahr die beste."
    if abstand < delta:
        return "info", f"Dieser eine Lauf ist „sicher“, die Wahl ist aber nicht die wahre beste (wahr {zahl(abstand, 3)} teurer, weniger als δ = {delta})."
    return "warning", f"Dieser eine Lauf ist „sicher“, die Wahl ist aber wahr {zahl(abstand)} teurer als die beste (nicht weniger als δ = {delta})."


def verdict_quellen(gesamt: float, quoten, namen, delta: int):
    """Experiment 3: Welche Quelle allein erzeugt die Grenze? quoten: je Quelle die Quote, wenn nur diese Rate geschätzt ist."""
    if gesamt >= C.MARKE_KAUM:
        return "success", f"Hier liegt schon die Gesamtgrenze bei {anteil(gesamt)}; eine Zerlegung nach Quellen lohnt nicht."
    unter = [i for i, q in enumerate(quoten) if q < C.MARKE_KAUM]
    marke = anteil(C.MARKE_KAUM, 0)
    if len(unter) == 1:
        i = unter[0]
        satz = (f"Allein geschätzt senkt nur die Quelle **{namen[i]}** die Quote PGS({delta}) unter {marke}: {anteil(quoten[i])}; jede andere "
                f"allein lässt sie bei mindestens {marke}. Mit allen vier geschätzten Raten sind es {anteil(gesamt)}.")
        if quoten[i] < gesamt:
            satz += " Allein geschätzt ist diese Quelle hier also schlechter als alle vier zusammen."
        elif 1.0 - quoten[i] < 0.5 * (1.0 - gesamt):
            satz += " Ihr Abstand zu 100 % ist weniger als halb so groß wie der mit allen vier."
        return "info", satz + " Die Einzelwerte sind keine Zerlegung der Lücke."
    if unter:
        liste = ", ".join(f"{namen[i]} {anteil(quoten[i])}" for i in unter)
        return "info", f"Hier liegen mehrere Quellen schon allein unter {marke}: {liste}."
    return "info", f"Keine Quelle allein erzeugt sie: Jede einzeln geschätzte Rate lässt PGS({delta}) bei mindestens {marke}."


def satz_mehrkosten(mk, beste_kosten: float) -> str:
    """Satz unter der Verteilung der Mehrkosten. mk: ergebnisse.Mehrkosten (anteile nach wahren Mehrkosten aufsteigend), beste_kosten: wahre
    Kosten der besten Verteilung. Wählt kein Datensatz eine Verteilung ab der Schwelle, nennt der Satz stattdessen die drittbeste."""
    null = f"{anteil(mk.anteile[0][2], 0)} der Datensätze wählen die beste und zahlen nichts"
    schwelle = f"{zahl(mk.schwelle, 2)} ({zahl(100 * mk.schwelle / beste_kosten, 1)} %)"
    if mk.anteil_weit > 0:
        return f"Das Mittel allein täuscht: {null}, und {anteil(mk.anteil_weit, 2)} wählen eine Verteilung, die mindestens {schwelle} teurer ist."
    satz = f"{null}; keiner der {ganz(mk.anzahl)} Datensätze wählt eine Verteilung, die mindestens {schwelle} teurer ist."
    name, extra, haeufig = mk.anteile[2]
    if haeufig > 0:
        satz += f" {anteil(haeufig, 1)} wählen die drittbeste {name} und zahlen je Schicht {zahl(extra, 2)} mehr."
    else:
        satz += f" Alle übrigen wählen die zweitbeste {mk.anteile[1][0]}, die {zahl(mk.anteile[1][1], 3)} teurer ist."
    return satz


def verdict_verschiebung(quelle_name: str, prozent: int, wahl_name: str, ist_beste: bool, abstand: float, delta: int):
    kopf = f"Liegt nur die Quelle {quelle_name} um {'+' if prozent > 0 else ('−' if prozent < 0 else '')}{abs(prozent)} % daneben, "
    if ist_beste:
        return "success", kopf + f"bleibt die Grenzwahl die wahr beste **{wahl_name}**."
    if abstand < delta:
        return "info", kopf + f"wird **{wahl_name}** gewählt: wahr {zahl(abstand, 3)} teurer, das zählt bei PGS({delta}) noch."
    return "warning", kopf + f"wird **{wahl_name}** gewählt: wahr {zahl(abstand)} teurer, das zählt bei PGS({delta}) nicht mehr."


def _wirkung(x: float, se: float, basis: float, wer: str, kennzahl: str):
    """Gemeinsame Reihenfolge der Verdikte für Regeln und Zuteilung. x: Änderung in Punkten, se: gepaarter Standardfehler in Punkten,
    basis: Vergleichsquote (Anteil)."""
    if x >= C.HILFT_PUNKTE and x > C.SE_FAKTOR * se:
        return "success", f"{wer} hilft hier ({kennzahl}: {_punkte(x)})."
    if x < 0 and -x > C.SE_FAKTOR * se:
        return "warning", f"{wer} schadet hier ({kennzahl}: {_punkte(x)})."
    rest = round(100.0 * (1.0 - basis), 9)          # gerundet, damit genau 10 Punkte nicht an der letzten Binärstelle hängen
    if rest < C.KAUM_ZU_GEWINNEN_PUNKTE:
        return "info", f"Es ist kaum etwas zu gewinnen ({kennzahl}: höchstens +{zahl(rest, 1)} Punkte); gemessen: {_punkte(x)}."
    return "info", f"{wer} verschiebt wenig ({kennzahl}: {_punkte(x)})."


def verdict_regel(kennzahl: str, x: float, se: float, basis: float):
    return _wirkung(x, se, basis, "Diese Regel", kennzahl)


def verdict_zuteilung(x: float, se: float, basis: float, kennzahl: str = "PGS(2)"):
    return _wirkung(x, se, basis, "Diese Zuteilregel", kennzahl)


def verdict_familie(h: float, zelle):
    if h == 0.0:
        if np.all(zelle.pcs == 1.0):
            lo, hi = zelle.spanne_beste
            return "success", (f"Nullprobe (per Bauart): Alle reagieren gleich, die Wahl ist in jeder Instanz bei jedem Datensatz richtig, obwohl der geschätzte "
                               f"Wert der besten zwischen {zahl(lo)} und {zahl(hi)} liegt (5 bis 95 % der Datensätze mit stabiler Station; wahr 2,33).")
        return "error", "Die Nullprobe ist verfehlt; bei gleichem Auftragsmix darf das nicht vorkommen."
    if zelle.median >= C.MARKE_KAUM:
        return "success", f"In dieser Einstellung stört das Eingabemodell kaum (Median der PCS {anteil(zelle.median)}; 10 % der Instanzen liegen unter {anteil(zelle.q10)})."
    return "info", f"Median der PCS {anteil(zelle.median)}; jede zehnte Instanz liegt unter {anteil(zelle.q10)}."


def vert_name(i: int) -> str:
    return V.name(E.verteilungen()[i])
