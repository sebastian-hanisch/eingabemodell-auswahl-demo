# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
"""Bis wohin helfen mehr Läufe? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Wer die beste Variante mit Simulation sucht, muss die Eingaberaten aus Daten schätzen. Die Demo zeigt an einer simulierten Lkw-Abfertigung, bis zu
welcher Trefferquote mehr Läufe helfen, wenn die aus je m Beobachtungen geschätzten Raten eingesetzt werden, was unter den geprüften Mitteln am
stärksten half (mehr Daten), was wenig half (Posterior-Regeln) und was ohne Kenntnis der Wahrheit nicht gelang (die geprüfte Datenzuteilung);
ein zweites Beispiel zeigt, wann der Schätzfehler gar nicht wirkt.

Lauffähig mit: streamlit run app.py
"""

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import pandas as pd
import streamlit as st

import ema_constants as C
import ema_daten as D
import ema_ergebnisse as E
import ema_evaluation as ev
from ema_format import anteil, ganz, zahl
from ema_layout import dunkles_design, kopf_css
from ema_pdf_export import erstelle_pdf, tabelle
from ema_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
    wert,
)
from ema_visualization import (
    build_familie,
    build_kosten,
    build_kurve,
    build_mehrkosten,
    build_mix,
    build_modell,
    build_quellen,
    build_regeln,
    build_verschiebung,
)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Bis wohin helfen mehr Läufe? – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False, max_entries=64)
def _datensatz(m, seed):
    return ev.datensatz(m, seed)


@st.cache_data(show_spinner=False, max_entries=64)
def _einzellauf(m, seed, art, wert_):
    ds = _datensatz(m, seed)
    return ev.einzellauf(ds.raten, ds.modell, m, seed, art, wert_)


@st.cache_data(show_spinner=False, max_entries=64)
def _verschiebung(quelle, prozent):
    return ev.verschiebung(quelle, prozent)


@st.cache_data(show_spinner=False, max_entries=32)
def _familie(seed, h, abstand, m, lage):
    return ev.familie(seed, h, abstand, m, lage)


def _tabelle(zeilen, spalten):
    st.dataframe(pd.DataFrame(zeilen, columns=spalten), hide_index=True, width="stretch")


def _verfahren_name(kennung):
    art, n = C.VERFAHREN[kennung]
    return f"gleich verteilt, {ganz(n)} Läufe je Verteilung" if art == "fest" else f"KN mit δ_KN = {n} (n0 = {C.KN_N0})"


def _punkte(x):
    return ("+" if x > 0 else "−" if x < 0 else "") + zahl(abs(x), 1)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in ema_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("📏 Bis wohin helfen mehr Läufe?")
st.markdown(
    """
Eine Simulation sucht die **beste Variante**, aber ihre Eingaben, etwa Ankunfts- und Bedienraten, werden aus **Daten geschätzt**.
Mehr Läufe verringern nur den Zufall der Simulation. Den **Fehler im Eingabemodell** (input uncertainty) verringern sie nicht.
Die Demo misst an einer Lkw-Abfertigung, bis zu welcher **Trefferquote** mehr Läufe helfen, und was die Grenze verschiebt.
Weiter unten: fünf Experimente, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

with st.expander("So entsteht die Auswahl: Daten → Modell → Läufe → Wahl", expanded=True):
    st.markdown(
        """
1. **Daten:** Für die Ankunftsrate λ und die Bedienraten der drei Stufen gibt es je **m Beobachtungen** (Zeiten zwischen Ankünften bzw. Bediendauern). Jede Rate wird als m ÷ Summe der Zeiten
   geschätzt (**Maximum Likelihood**). Ein **Datensatz** ist ein Satz dieser vier Schätzwerte; er gilt für alle Varianten gleich. Falsch ist hier **nur der Parameter**: Die Verteilungsform (exponentiell) und alles Übrige stimmen.
2. **Modell:** Simuliert wird mit den **geschätzten** Raten.
3. **Läufe:** Ein Lauf ist eine 8-Stunden-Schicht ab leerem Gate. Gesucht ist unter **15 Verteilungen** von 10 Arbeitskräften auf Einfahrt, Prüfung und Laderampe (je Stufe mindestens 2) die mit den kleinsten erwarteten Kosten
   (Lkw-Stunden an der Anlage plus 3 je abgewiesenem Lkw; Plätze 12, 8 und 8).
4. **Wahl:** Mit unendlich vielen Läufen bleibt die Verteilung mit den kleinsten Kosten **unter den geschätzten Raten**, die **Grenzwahl**. Dafür braucht es keine Simulation: Die Demo rechnet die erwarteten Kosten exakt (Markov-Kette).

**Zwei Quoten** über **viele Datensätze** (und bei endlich vielen Läufen auch über die Läufe): **PCS** (probability of correct selection), der Anteil der Datensätze, in denen die wahr beste gewählt wird, und
**PGS(δ)** (probability of good selection), der Anteil, in dem die gewählte **wahr weniger als δ** teurer ist als die beste. Für **einen** Datensatz ist die Grenzwahl nur richtig oder falsch.
Die Lkw-Abfertigung ist ein Prüfstand mit bekannter Wahrheit, kein Fall aus der Praxis.
"""
    )
    _tabelle(
        [("Grenzwahl (unendlich viele Läufe)", "die billigste Verteilung unter den geschätzten Raten, exakt gerechnet", "Experimente 1, 3 und 4"),
         ("gleich verteilt", "jede Verteilung bekommt gleich viele Läufe n; gewählt wird das kleinste Kostenmittel", "Experimente 1 und 2"),
         ("KN (Kim und Nelson)", "streicht nach n0 = 20 Läufen fortlaufend Verteilungen, die sichtbar teurer sind, bis eine übrig ist; hat den Abstand δ_KN als Eingabe. Zugesagt ist (bei normalen Läufen) "
          "die richtige Wahl **mit mindestens 95 % Wahrscheinlichkeit**, wenn die beste mindestens δ_KN vorn liegt, und zwar **im Modell, aus dem simuliert wird**; eine Zusage der guten Wahl (PGS) gibt es nicht. "
          "Die Schichtkosten sind nicht normal.", "Experimente 1 und 2"),
         ("„sicher“", "Prüfung eines Laufs mit gleich verteiltem Budget: Die gewählte liegt vor jeder der 14 anderen signifikant (einseitig, Bonferroni, 95 %, aus den Läufen).", "Experiment 2"),
         ("Posterior-Regeln und Datenzuteilung", "Gegenmittel, die dieselben Daten anders nutzen oder anders erheben", "Experimente 3 und 4")],
        ["Verfahren", "was es tut", "wo in dieser Demo"])

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Eingabedaten und Ziel**")
    st.select_slider("Beobachtungen je Quelle (m)", C.M_WERTE, key="m_wahl", format_func=ganz,
                     help="Je m Zeiten für λ und für die drei Bedienraten, zusammen 4·m Beobachtungen.")
    st.radio("Ziel δ (Kosten je Schicht)", C.DELTA_WERTE, key="delta_wahl", horizontal=True,
             help="Gezählt wird, wie oft die Wahl wahr weniger als δ teurer ist als die beste: PGS(δ).")
    st.number_input("Zufalls-Seed (Einzeldatensatz, Einzellauf, zweites Beispiel)", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neue Daten ziehen", width="stretch", on_click=randomize_seed)
    st.caption("Die vorgerechneten Quoten hängen nicht am Zufalls-Seed.")

sync_query_params()

m = int(wert("m_wahl"))
delta = int(wert("delta_wahl"))
seed = int(wert("seed_input"))
namen = E.namen()
wahr = E.wahre_kosten()
beste = E.beste()

# --- Primäransicht: ein Datensatz ------------------------------------------------------------------------------------------------------------
st.markdown("## 🎯 Ein Datensatz")
st.markdown(f"Je Quelle {ganz(m)} Beobachtungen. Die vier Schätzwerte gehen in das Modell, aus dem alle 15 Verteilungen bewertet werden.")
ds = _datensatz(m, seed)
spalten = st.columns(4)
for j, spalte in enumerate(spalten):
    rel = 100 * (ds.raten[j] / D.WAHR[j] - 1)
    spalte.metric(D.QUELLEN_NAMEN[j] + " (je Stunde" + (")" if j == 0 else " und Kraft)"), zahl(ds.raten[j]), delta=f"wahr {zahl(D.WAHR[j], 0)}: {_punkte(rel)} %", delta_color="off")
m1, m2, m3 = st.columns(3)
m1.metric("Grenzwahl (unendlich viele Läufe)", namen[ds.wahl])
m2.metric("wahre Mehrkosten der Grenzwahl", zahl(ds.abstand_wahr, 3), delta=f"{zahl(100 * ds.abstand_wahr / wahr[beste], 1)} % über der besten {namen[beste]}", delta_color="off")
m3.metric("Wert der gewählten im Modell", zahl(ds.modell[ds.wahl]), delta=f"wahr {zahl(wahr[ds.wahl])}", delta_color="off")
kind, text = ev.verdict_datensatz(namen[ds.wahl], ds.wahl == beste, ds.abstand_wahr, 100 * ds.abstand_wahr / wahr[beste], delta)
getattr(st, kind)(text)
st.plotly_chart(build_kosten(namen, wahr, ds.modell, ds.wahl, beste), width="stretch", key="main_chart")
st.caption("Grauer Strich: wahre erwartete Kosten je Schicht. Punkt: erwartete Kosten unter den geschätzten Raten (beides exakt, ohne Simulation). Die Linie dazwischen zeigt, wie weit das Modell daneben liegt.")
if st.button("📄 PDF erstellen", key="pdf_knopf"):
    einstellungen = [("Beobachtungen je Quelle", ganz(m)), ("Zufalls-Seed", str(seed)),
                     ("Geschätzte Raten (lambda, Einfahrt, Prüfung, Laderampe)", ", ".join(zahl(v) for v in ds.raten))]
    saetze = [ev.verdict_datensatz(namen[ds.wahl], ds.wahl == beste, ds.abstand_wahr, 100 * ds.abstand_wahr / wahr[beste], delta)[1],
              "Alle Kosten sind erwartete Kosten je Schicht (exakt gerechnet). Nur Parameterfehler, die Verteilungsform stimmt."]
    pdf = erstelle_pdf("Bis wohin helfen mehr Läufe? - ein Datensatz", einstellungen, ("Verteilung", "wahre Kosten", "Kosten im Modell", "wahre Mehrkosten"),
                       tabelle(namen, wahr, ds.modell, ds.wahl), saetze)
    st.session_state["pdf"] = ((m, seed, delta), pdf)
if st.session_state.get("pdf") and st.session_state["pdf"][0] == (m, seed, delta):
    st.download_button("📥 PDF herunterladen", st.session_state["pdf"][1], file_name="eingabemodell_auswahl.pdf", mime="application/pdf", key="pdf_download")

st.markdown("---")

# --- Experiment 1: Läufe gegen Daten ----------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 1: Bis wohin helfen mehr Läufe?")
st.markdown("Die gestrichelte Linie ist die Trefferquote mit **unendlich vielen** Läufen, wenn die Schätzwerte eingesetzt werden, als wären sie wahr (Anteil über 4 000 vorgerechnete Datensätze); andere Entscheidungsregeln (Experiment 4) können darüber liegen. Die Punkte sind **echte Auswahlverfahren** auf frisch simulierten "
            "Schichten, je Datensatz unter dessen geschätzten Raten; vorgerechnet für m = 100 und 500.")
st.selectbox("Verfahren mit endlich vielen Läufen", C.VERFAHREN_WAHL, key="e1_verfahren", format_func=_verfahren_name)
kennung = wert("e1_verfahren")
art, n_oder_d = C.VERFAHREN[kennung]
punkt = E.echt(m, art, n_oder_d, delta)
reihe = sorted((E.echt(m, a, w, delta) for a, w in E.verfahren_schluessel(m) if a == art), key=lambda p: p.laeufe)
grenze = E.grenz_quote(m, delta)
st.plotly_chart(build_kurve(m, delta, (art, n_oder_d)), width="stretch", key="e1_kurve")
kind, text = ev.verdict_grenze(m, delta, grenze.wert)
getattr(st, kind)(text)
kind, text = ev.verdict_endlich(_verfahren_name(kennung) + (f", im Mittel {ganz(punkt.laeufe)} Läufe über alle Verteilungen" if punkt and art == "kn" else ""), punkt, reihe,
                                E.reihen_schritt(m, art, delta))
getattr(st, kind)(text)
st.caption("Balken an den Punkten: ±2 Standardfehler der Quote. Die kurzen violetten Striche sind die Grenze auf denselben Datensätzen wie der Punkt (m = 500 mit 200, 500 und 1 000 Läufen je Verteilung "
           "sowie KN mit δ_KN = 2: 1 000 Datensätze; sonst 2 000). Ob eine Quote über der Grenze liegen kann, ist hier gemessen, nicht bewiesen: Bei einem einzelnen Datensatz kann der Zufall in den Läufen "
           "die wahr beste treffen, obwohl das geschätzte Modell sie nicht vorn sieht.")

st.markdown("**Die Grenze für jedes m** (4 000 Datensätze je m; Trefferquoten, Mehrkosten und Anteile über diese Datensätze)")
zeilen = []
for mm in C.M_WERTE:
    mk = E.mehrkosten(mm)
    zeilen.append((ganz(mm), anteil(E.grenz_quote(mm, None).wert), anteil(E.grenz_quote(mm, 2).wert), anteil(E.grenz_quote(mm, 5).wert),
                   f"{zahl(mk.mittel, 2)} ({zahl(mk.mittel_prozent, 2)} %)", anteil(mk.anteil_weit, 2)))
_tabelle(zeilen, ["m", "PCS", "PGS(2)", "PGS(5)", "mittlere Mehrkosten", f"Mehrkosten ab {zahl(E.mehrkosten(m).schwelle, 2)}"])
st.caption(f"Die PCS taugt hier nicht als Maß: Die zweitbeste Verteilung {namen[sorted(range(15), key=lambda i: wahr[i])[1]]} ist wahr nur {zahl(sorted(wahr)[1] - wahr[beste], 3)} teurer, "
           f"die dritte {zahl(sorted(wahr)[2] - wahr[beste], 3)}. Deshalb zählt PGS(2) (am Vehikel dasselbe wie PGS(1)).")

st.markdown(f"**Wie sich die Mehrkosten verteilen** (unendlich viele Läufe, m = {ganz(m)}, {ganz(E.mehrkosten(m).anzahl)} Datensätze)")
mk = E.mehrkosten(m)
st.plotly_chart(build_mehrkosten(mk), width="stretch", key="e1_mehrkosten")
st.markdown(f"Im Mittel {zahl(mk.mittel, 2)} je Schicht ({zahl(mk.mittel_prozent, 2)} % der Bestkosten, Standardfehler {zahl(mk.se_prozent, 2)} Prozentpunkte). "
            + ev.satz_mehrkosten(mk, float(wahr[beste])))

st.markdown("**Ein Lauf** auf frischen Schichten unter den geschätzten Raten des Datensatzes oben")
with st.spinner("Eine Auswahl läuft auf frischen Schichten (meist unter 2 Sekunden, KN mit δ_KN = 2 oder auf einem ausgelasteten Rechner bis etwa 5 Sekunden) …"):
    lauf = _einzellauf(m, seed, art, n_oder_d)
l1, l2, l3 = st.columns(3)
l1.metric("gewählt", namen[lauf.wahl], delta="wie die Grenzwahl" if lauf.gleich_grenzwahl else f"Grenzwahl: {namen[ds.wahl]}", delta_color="off")
l2.metric("wahre Mehrkosten", zahl(lauf.abstand_wahr, 3), delta="weniger als δ" if lauf.abstand_wahr < delta else "nicht weniger als δ", delta_color="off")
l3.metric("Läufe über alle Verteilungen", ganz(lauf.laeufe), delta=_verfahren_name(kennung), delta_color="off")
st.caption("Ein einzelner Lauf belegt keine Quote: Er hängt am Datensatz und am Zufall in den Schichten.")

st.markdown("---")

# --- Experiment 2: die Falle ---------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 2: Sicher im falschen Modell (die Falle)")
st.markdown("**Die Falle:** Ein Verfahren meldet eine sehr hohe Trefferquote oder ein Lauf wirkt „sicher“. Beides gilt für das **geschätzte** Modell. Hier steht daneben, wie oft die Wahl "
            "gegen die **Wahrheit** gut ist. Vorgerechnet für m = 100 und 500.")
c1, c2 = st.columns(2)
c1.radio("Beobachtungen je Quelle (m)", C.E2_M_WERTE, key="e2_m", horizontal=True)
c2.selectbox("Verfahren", C.E2_VERFAHREN, key="e2_verfahren", format_func=_verfahren_name)
e2_m = int(wert("e2_m"))
e2_art, e2_wert = C.VERFAHREN[wert("e2_verfahren")]
vgl = E.modellvergleich(e2_m, e2_art, e2_wert, delta)
if vgl is not None:
    st.plotly_chart(build_modell(vgl, delta), width="stretch", key="e2_balken")
kind, text = ev.verdict_modell(vgl, delta)
getattr(st, kind)(text)
zeilen = []
for a, w in E.verfahren_schluessel(e2_m):
    v = E.modellvergleich(e2_m, a, w, delta)
    zeilen.append((_verfahren_name(("g" if a == "fest" else "kn") + str(w)), ganz(v.anzahl), anteil(v.im_modell), anteil(v.wahr),
                   "–" if v.sicher is None else anteil(v.sicher), "–" if v.sicher is None else anteil(v.sicher_nicht_beste),
                   "–" if v.sicher is None else anteil(v.sicher_nicht_gut)))
st.markdown(f"**Alle vorgerechneten Zellen für m = {e2_m}** (δ = {delta}; die drei rechten Spalten sind Anteile **aller** Datensätze)")
_tabelle(zeilen, ["Verfahren", "Datensätze", f"im Modell gut (< {delta})", f"wahr gut (< {delta})", "„sicher“", "„sicher“, nicht die wahre beste", f"„sicher“, nicht weniger als {delta}"])
st.caption("„Sicher“ gibt es nur beim gleich verteilten Budget. KN hat keine Zusage der guten Wahl; die Quoten „im Modell“ sind Messungen, und die Schichtkosten sind nicht normal. Rinott unter geschätzten Raten ist nicht gemessen.")
if e2_art == "fest":
    st.markdown(f"**Die „sicher“-Prüfung eines Laufs** am Datensatz oben (m = {ganz(m)}, {ganz(e2_wert)} Läufe je Verteilung, frisch simuliert)")
    with st.spinner("Eine Auswahl läuft auf frischen Schichten (meist unter 2 Sekunden, KN mit δ_KN = 2 oder auf einem ausgelasteten Rechner bis etwa 5 Sekunden) …"):
        lauf2 = _einzellauf(m, seed, "fest", e2_wert)
    kind, text = ev.verdict_sicher(lauf2.sicher, lauf2.wahl == beste, lauf2.abstand_wahr, delta)
    getattr(st, kind)(f"Gewählt: **{namen[lauf2.wahl]}**. " + text)
else:
    st.caption("Die „sicher“-Prüfung gibt es nur beim gleich verteilten Budget.")

st.markdown("---")

# --- Experiment 3: welche Daten fehlen -------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 3: Welche Daten fehlen?")
st.markdown(f"**Nur eine Rate geschätzt:** Die drei anderen Raten sind die wahren. Grenzwahl auf denselben 4 000 Datensätzen (m = {ganz(m)}); die Kosten kommen dafür aus einer Interpolation über die eine "
            "Rate, geprüft gegen die exakte Rechnung.")
quellen = E.quellen_quoten(m, delta)
st.plotly_chart(build_quellen(list(D.QUELLEN_NAMEN), [q.wert for q in quellen], grenze.wert, delta), width="stretch", key="e3_quellen")
kind, text = ev.verdict_quellen(grenze.wert, [q.wert for q in quellen], D.QUELLEN_KURZ, delta)
getattr(st, kind)(text)

st.markdown("**Dieselbe Datenmenge anders verteilen** (zusammen 4·m Beobachtungen, Grenzwahl; vorgerechnet mit einem Ersatzmodell der Kosten)")
z = E.zuteilung(m)
st.markdown(
    "* **gleich verteilt:** m je Quelle.\n"
    "* **Zuteilregel ohne Wahrheit:** erst m/2 je Quelle erheben, daraus die Raten schätzen und mit einer linearen Näherung (Delta-Methode) die Aufteilung der restlichen 2·m wählen, bei der "
    "die geschätzte Chance am kleinsten ist, dass eine um mehr als 2 teurere Verteilung vorn erscheint. Das Ziel dieser Regel ist PGS(2).\n"
    "* **dieselbe Regel mit den wahren Raten (Orakel):** kennt, was man gerade nicht weiß.\n"
    "* **beste feste Aufteilung (mit Wahrheit ausgesucht):** aus 84 Aufteilungen in Zehnteln die mit der höchsten PGS(2) auf getrennten Datensätzen, ebenfalls nur mit Kenntnis der Wahrheit möglich."
)
if z is None:
    st.info(f"Für m = {ganz(m)} sind die Aufteilungen nicht gemessen (nur m = 100, 500 und 2 000).")
else:
    labels = {"gleich": "gleich verteilt", "pilot": "Zuteilregel ohne Wahrheit", "orakel": "dieselbe Regel, wahre Raten (Orakel)", "fest": "beste feste Aufteilung (mit Wahrheit ausgesucht)"}
    zeilen = []
    for key, label in labels.items():
        v = z["varianten"][key]
        anteile = " / ".join(f"{100 * a:.0f}".replace(".", ",") for a in v["anteile"])
        zeilen.append((label, anteile, anteil(v["pgs2"][0]), "–" if key == "gleich" else _punkte(v["pgs2"][1]), anteil(v["pgs5"][0]), "–" if key == "gleich" else _punkte(v["pgs5"][1])))
    _tabelle(zeilen, ["Aufteilung", "Anteile λ / Einfahrt / Prüfung / Rampe in % (Mittel)", "PGS(2)", "Änderung PGS(2) in Punkten", "PGS(5)", "Änderung PGS(5) in Punkten"])
    v = z["varianten"]["pilot"]
    kind, text = ev.verdict_zuteilung(v["pgs2"][1], v["pgs2"][2], z["varianten"]["gleich"]["pgs2"][0])
    getattr(st, kind)(text)
    st.caption(f"{ganz(z['datensaetze'])} Datensätze, gepaart (dieselbe Folge von Beobachtungen je Quelle); Änderung gegen gleich verteilt. Geprüft ist nur diese eine Zuteilregel.")

st.markdown("**Eine Rate verschieben** (die drei anderen richtig; exakt gerechnet)")
c1, c2 = st.columns(2)
c1.selectbox("Quelle", C.E3_QUELLEN, key="e3_quelle", format_func=lambda j: D.QUELLEN_NAMEN[j])
c2.slider("Abweichung vom wahren Wert in %", *bounds("e3_shift"), key="e3_shift", format="%d %%")
q_j = int(wert("e3_quelle"))
with st.spinner("15 exakte Ketten …"):
    vs = _verschiebung(q_j, int(wert("e3_shift")))
st.plotly_chart(build_verschiebung(namen, wahr, vs.modell, vs.wahl), width="stretch", key="e3_verschiebung")
kind, text = ev.verdict_verschiebung(D.QUELLEN_NAMEN[q_j], vs.prozent, namen[vs.wahl], vs.wahl == beste, vs.abstand_wahr, delta)
getattr(st, kind)(text)
st.caption(f"Verschobene Rate: {zahl(vs.rate)} statt {zahl(D.WAHR[q_j], 0)} je Stunde. Im verschobenen Modell liegt die Gewählte {zahl(vs.vorsprung, 3)} vor der Zweiten. "
           f"Zum Vergleich: Der relative Standardfehler einer geschätzten Rate ist etwa 1/√m, bei m = {ganz(m)} also rund {zahl(100 / m ** 0.5, 1)} %.")

st.markdown("---")

# --- Experiment 4: klüger entscheiden ------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 4: Klüger entscheiden mit denselben Daten?")
st.markdown("Statt die vier Schätzwerte einzusetzen, kann man ihre Unsicherheit mitrechnen: **Posterior** der Raten (Jeffreys-Prior), 1 000 Ziehungen je Datensatz, und daraus entscheiden. "
            "Verglichen wird bei unendlich vielen Läufen auf denselben 4 000 Datensätzen; vorgerechnet mit einem Ersatzmodell der Kosten (nur so sind Millionen Auswertungen bezahlbar).")
_tabelle([(C.REGEL_NAMEN[r], C.REGEL_TEXTE[r]) for r in ("eingesetzt",) + C.E4_REGELN], ["Regel", "was sie tut"])
st.selectbox("Regel", C.E4_REGELN, key="e4_regel", format_func=lambda r: C.REGEL_NAMEN[r])
regel = wert("e4_regel")
st.caption(C.REGEL_TEXTE[regel])
block = E.regeln(m)
zeilen = []
for r in ("eingesetzt",) + C.E4_REGELN:
    b = block[r]
    zeilen.append((C.REGEL_NAMEN[r], anteil(b["pcs"][0]), anteil(b["pgs2"][0]), anteil(b["pgs5"][0])) + tuple(
        "–" if r == "eingesetzt" else f"{_punkte(b[k][1])} ± {zahl(b[k][2], 1)}" for k in ("pcs", "pgs2", "pgs5")))
_tabelle(zeilen, ["Regel", "PCS", "PGS(2)", "PGS(5)", "Änderung PCS (Punkte ± SE)", "Änderung PGS(2)", "Änderung PGS(5)"])
st.plotly_chart(build_regeln(block, C.REGEL_NAMEN), width="stretch", key="e4_chart")
for key, label in (("pcs", "PCS"), ("pgs2", "PGS(2)"), ("pgs5", "PGS(5)")):
    kind, text = ev.verdict_regel(label, block[regel][key][1], block[regel][key][2], block["eingesetzt"][key][0])
    getattr(st, kind)(text)
pruef = E.meta_pruefung()[str(m)]
fr = E.familie_regeln()
r_index = fr["regeln"].index(regel)
mittelwerte = [z_[r_index] for z_ in fr["mittel"]]
st.caption(f"Ersatzmodell bei m = {ganz(m)}: gegen die exakte Grenzwahl derselben 4 000 Datensätze gleiche Wahl in {anteil(pruef['gleiche_wahl'])}, gleiches PGS(2)-Urteil in {anteil(pruef['gleiches_pgs2'])}. "
           f"Zweites Beispiel (Auftragsmix, {len(fr['zellen'])} Zellen zu {fr['instanzen']} Instanzen, h = 0,25 / 0,5 / 1, m = 100 und 500, Abstand 5 %, ungünstigste Lage): Die mittlere PCS ändert die Regel "
           f"„{C.REGEL_NAMEN[regel]}“ um {_punkte(min(mittelwerte))} bis {_punkte(max(mittelwerte))} Punkte; der höchste Wert bei einer einzelnen Instanz ist {_punkte(max(g[r_index] for g in fr['groesste']))} Punkte.")
st.caption(f"**Vorsicht bei der PCS:** Sie unterscheidet zwei fast gleich teure Verteilungen, und bei ihr weicht das Ersatzmodell stärker ab als bei PGS(2). Mit eingesetzten Schätzwerten weicht die exakte PCS bei m = {ganz(m)} um "
           f"{_punkte(E.ersatz_abweichung(m, 'pcs'))} Punkte von der des Ersatzmodells ab (exakt minus Ersatzmodell), über alle sechs m um bis zu {zahl(max(abs(E.ersatz_abweichung(x, 'pcs')) for x in C.M_WERTE), 1)} Punkte; "
           f"bei PGS(2) sind es höchstens {zahl(max(abs(E.ersatz_abweichung(x, 'pgs2')) for x in C.M_WERTE), 2)} Punkte. PCS-Änderungen der Regeln, die nicht größer sind als diese Abweichung, liegen also in ihrer Größenordnung; ob sie exakt gerechnet ebenso ausfallen, ist nicht gemessen.")

st.markdown("---")

# --- Experiment 5: wann passiert es ------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 5: Wann passiert es überhaupt? (zweites Beispiel)")
st.markdown(
    "An der Lkw-Abfertigung gibt es keinen Regler „wie verschieden reagieren die Varianten“. Dafür hier ein zweites, selbst entworfenes Beispiel, **Auftragsmix**: zehn Warteschlangen mit je einer Station "
    "(M/G/1). Ein Auftrag ist mit bekanntem Anteil eine von drei Arten; jede Art dauert exponentiell mit Mittel 0,7 (wahr für alle drei), Ankunftsrate 1. In Wahrheit ist damit **jede** Variante dieselbe "
    "Station (mittlere Durchlaufzeit 2,33), sie unterscheiden sich nur um feste Zeiten; Variante V0 ist die beste. Geschätzt werden λ und die drei Dauern aus je m Beobachtungen. "
    "Der Regler **h** mischt die Anteile: a = (1 − h)·(1/3, 1/3, 1/3) + h·(zufällige Mischung). Gezeigt wird nur der Grenzfall (unendlich viele Läufe) und nur die PCS; kein Auswahlverfahren."
)
c1, c2, c3, c4 = st.columns(4)
c1.select_slider("h: wie verschieden die Varianten reagieren", C.E5_H_WERTE, key="e5_h", format_func=lambda v: zahl(v, 2).rstrip("0").rstrip(","))
c2.select_slider("Abstand zur besten (in % von 2,33)", C.E5_ABSTAENDE, key="e5_abstand", format_func=lambda v: f"{100 * v:.0f} %")
c3.select_slider("Beobachtungen je Quelle (m)", C.M_WERTE, key="e5_m", format_func=ganz)
c4.radio("Lage", C.E5_LAGEN, key="e5_lage",
         captions=["alle anderen genau um den Abstand schlechter", "eine um den Abstand, die übrigen weiter (um 1 + 2·Exp(1) mal den Abstand)"])
e5 = (float(wert("e5_h")), float(wert("e5_abstand")), int(wert("e5_m")), wert("e5_lage"))
with st.spinner("400 Instanzen × 2 000 Datensätze (rund 1 bis 2 Sekunden) …"):
    inst, zelle = _familie(seed, *e5)
f1, f2, f3, f4 = st.columns(4)
f1.metric("Median der PCS", anteil(zelle.median))
f2.metric("10 % der Instanzen unter", anteil(zelle.q10))
f3.metric("90 % der Instanzen unter", anteil(zelle.q90))
f4.metric("ohne stabile Station", anteil(zelle.ersatz_anteil, 2), delta="dann zählt die Ersatzregel", delta_color="off")
st.plotly_chart(build_familie(zelle), width="stretch", key="e5_hist")
kind, text = ev.verdict_familie(e5[0], zelle)
getattr(st, kind)(text)
st.caption("400 Instanzen (je zufällige Mischungen), je Instanz Anteil über dieselben 2 000 Datensätze; Instanzen und Datensätze hängen am Zufalls-Seed. Ist im geschätzten Modell keine Station stabil "
           "(Auslastung ≥ 1), entscheidet die Ersatzregel: kleinste Auslastung, dann kleinste feste Zeit. Bei h = 0 ist die Wahl auch dann richtig, per Bauart.")
st.slider("Eine Instanz ansehen (Nummer)", *bounds("e5_instanz"), key="e5_instanz")
nr = int(wert("e5_instanz")) - 1
anteile_mix = (1 - e5[0]) / 3 + e5[0] * inst.w[nr]
st.plotly_chart(build_mix(anteile_mix), width="stretch", key="e5_mix")
st.caption(f"Instanz {nr + 1}: PCS bei unendlich vielen Läufen {anteil(float(zelle.pcs[nr]))}. Je gleicher die Balken, desto gleicher reagieren die Varianten auf den Fehler in den geschätzten Dauern.")

st.markdown("---")

# --- Grenzen ----------------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Die Verteilungsform stimmt** (exponentiell) | Nur der Parameterfehler ist gemessen. Mehr Daten beheben eine falsche Form nicht (das Modell bleibt falsch); ob sie hier die Wahl ändert, ist nicht gemessen. | - |
| **Unabhängige, zeitlich gleichbleibende Eingaben** | Abhängige oder tageszeitabhängige Ankünfte und Bedienungen sind nicht gemessen. | - |
| **Viele Läufe** | Mit wenigen Läufen kommt zum Eingabefehler der Zufall der Simulation (Experiment 1). Wie viel Vertrauen Läufe allein verdienen, zeigt die Auswertung von Läufen. | [output-analysis-demo](https://github.com/sebastian-hanisch/output-analysis-demo) |
| **Ein Intervall über die Läufe genügt** | Ein Intervall aus den Läufen wird mit mehr Läufen schmaler und enthält den Eingabefehler nicht. Intervalle, die beide Unsicherheiten umfassen, gibt es in der Literatur (Xie, Nelson und Barton); die Demo baut keins. | - |
| **Daten sind der Eingang** | Sind bei einer Entscheidung aus Szenarien die Szenarien selbst die Beobachtungen, sind mehr Szenarien mehr Daten, und einen zusätzlichen Simulationsfehler gibt es nicht. Werden die Szenarien dagegen aus einem geschätzten Modell gezogen, gibt es beide Fehler. | [saa-demo](https://github.com/sebastian-hanisch/saa-demo), [stichprobenbaum-demo](https://github.com/sebastian-hanisch/stichprobenbaum-demo) |
| **Ein einzelner geschätzter Parameter** | Kippt eine Entscheidung an einer geschätzten Größe, hilft die Schwelle: wie weit der Schätzwert daneben liegen darf (siehe Experiment 3 „Eine Rate verschieben“). | [kipp-schwelle-demo](https://github.com/sebastian-hanisch/kipp-schwelle-demo) |
"""
)
st.markdown("Was die Zusage eines Auswahlverfahrens meint (die beste oder eine fast so gute zu wählen), zeigt [auswahlzusage-demo](https://github.com/sebastian-hanisch/auswahlzusage-demo).")

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben.** Verteilungen $s = 1, \dots, 15$, wahre Raten $\theta = (\lambda, \mu_1, \mu_2, \mu_3)$ und die erwarteten Schichtkosten $J_s(\theta)$ (Lkw-Stunden plus 3 je abgewiesenem Lkw, 8 h ab leerem Gate).
Für die Verteilungsform ist alles bekannt, nur $\theta$ wird geschätzt: aus je $m$ exponentiellen Zeiten $T_{j1}, \dots, T_{jm}$ je Quelle $j$ (Maximum Likelihood)

$$\hat\theta_j = \frac{m}{\sum_{i=1}^{m} T_{ji}}$$

**Grenzwahl** (unendlich viele Läufe): Die Mittel aller Läufe nähern sich den Kosten unter dem geschätzten Modell, also

$$S(\hat\theta) = \arg\min_{s} J_s(\hat\theta)$$

**Trefferquoten** über die Datensätze (also über die Zufälligkeit von $\hat\theta$), mit $J^*(\theta) = \min_s J_s(\theta)$:

$$\mathrm{PCS} = P\big(J_{S(\hat\theta)}(\theta) = J^*(\theta)\big)$$

$$\mathrm{PGS}(\delta) = P\big(J_{S(\hat\theta)}(\theta) - J^*(\theta) < \delta\big)$$

„Im geschätzten Modell gut“ ist dieselbe Ungleichung mit $J_s(\hat\theta)$ statt $J_s(\theta)$ auf beiden Seiten; die beiden Größen werden getrennt gerechnet.

**Kosten.** Zustand $(n_1, n_2, n_3)$ mit $n_1 \le 12$, $n_2, n_3 \le 8$ (1 053 Zustände). Stufe $i$ bedient $\min(n_i, s_i, \text{freie Plätze dahinter})$ Lkw gleichzeitig. Mit der Uniformisierungsrate $L$ und
$P = I + Q/L$ ($Q$: Generatormatrix, $p_0$: leeres Gate, $N \sim$ Poisson$(8L)$) ist die erwartete Zeit je Zustand

$$\int_0^{8} p(t)\,dt = \sum_{i \ge 0} \frac{P(N > i)}{L}\; p_0 P^i$$

und $J_s$ das Skalarprodukt damit (Lkw an der Anlage plus $3\lambda$ in den Zuständen mit voller Einfahrt).

**„Sicher“** (gleich verteiltes Budget, $n$ Läufe je Verteilung, Mittel $\bar Y_s$, Varianz $v_s$ der Kosten, $b$ die gewählte): für alle $s \ne b$

$$\bar Y_s - \bar Y_b > z\,\sqrt{\frac{v_b + v_s}{n}}$$

mit $z = \Phi^{-1}(1 - 0{,}05/14)$.

**KN** (Kim und Nelson): mit $\eta = \tfrac12\left[(2\alpha/(k-1))^{-2/(n_0-1)} - 1\right]$, $h^2 = 2\eta(n_0-1)$ und $S_{il}^2$ der Varianz der Differenzen aus der ersten Stufe scheidet $i$ bei $r$ Läufen aus,
wenn für ein verbliebenes $l$ der Ertrag (minus Kosten) $\bar X_i(r) < \bar X_l(r) - W_{il}(r)$ ist, mit

$$W_{il}(r) = \max\left\{0,\ \frac{\delta_{KN}}{2r}\left(\frac{h^2 S_{il}^2}{\delta_{KN}^2} - r\right)\right\}$$

KN endet, sobald eine Verteilung übrig ist. Sind alle Grenzen zwischen den verbliebenen null und trotzdem mehrere übrig, liegen sie exakt gleichauf; dann endet KN ebenfalls, und unter ihnen entscheidet der Zufall (so hier festgelegt; bei stetig verteilten Läufen praktisch nur, wenn ihre Läufe identisch sind).

**Posterior** (Jeffreys-Prior, Dichte proportional zu $1/\theta_j$): $\theta_j$ ist Gamma-verteilt mit Form $m$ und Rate $m/\hat\theta_j$. Die Regeln wählen die häufigste Beste, den kleinsten Median
bzw. das kleinste 95-%-Quantil von $J_s(\theta)$ über Ziehungen daraus.

**Zuteilregel.** Nach einem Pilot von $m/2$ je Quelle mit Schätzung $\tilde\theta$, $b = \arg\min_s J_s(\tilde\theta)$, $\Delta_s = J_s(\tilde\theta) - J_b(\tilde\theta)$ und Gradient $g_{sj} = \partial J_s / \partial \ln\theta_j$ minimiert sie über die Anzahlen $n_j$

$$\sum_{s:\ \Delta_s > 2} \Phi\left(-\frac{\Delta_s}{\sqrt{\sum_j (g_{sj} - g_{bj})^2 / n_j}}\right)$$

**Zweites Beispiel** (M/G/1, Pollaczek-Khinchine), Auftragsart $j$ mit Anteil $a_{sj}$ und Dauer $\theta_j$, $E[S] = \sum_j a_{sj}\theta_j$, $E[S^2] = 2\sum_j a_{sj}\theta_j^2$, feste Zeit $c_s$:

$$J_s = E[S] + \frac{\lambda\,E[S^2]}{2\,(1 - \lambda\,E[S])} + c_s$$

**Literatur.** Song, Nelson und Hong, „Input Uncertainty and Indifference-Zone Ranking & Selection“, Winter Simulation Conference 2015 (gelesen in Teilen: Abschnitte 1 bis 3 und der Großteil von Abschnitt 4): Der gemeinsame Teil
des Eingabefehlers kürzt sich in den Differenzen; reagieren die Varianten verschieden darauf, kann die PCS auch mit unbegrenzt vielen Läufen unter 1 − α bleiben, unter starken Annahmen (gemischte Effekte, normal, gleiche Verzerrung für alle).
Diese Demo prüft deren Modell nicht, sondern misst am eigenen Beispiel. KN in der Fassung von Kim und Nelson, „Recent Advances in Ranking and Selection“, Winter Simulation Conference 2007. Xie, Nelson und Barton, arXiv 2011.04207
(gelesen: Zusammenfassung und Abschnitte 1 und 2). Fan, Hong und Zhang (Management Science 2020) wählen die im schlechtesten Fall beste Variante (nicht gelesen, nur Kurzangabe); das ist ein anderes Ziel, und die Quantilregel hier ist nicht deren Verfahren.
"""
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
