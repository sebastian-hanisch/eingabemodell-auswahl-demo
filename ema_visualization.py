"""Plotly-Diagramme (alle Achsen fest, Werte gerundet)."""

import numpy as np
import plotly.graph_objects as go

import ema_constants as C
import ema_ergebnisse as E
from ema_format import anteil, ganz, zahl


def _fest(fig, hoehe=360, legende=True):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=30, b=10), showlegend=legende,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
    return fig


def build_kosten(namen, wahr, modell, wahl, beste):
    """Je Verteilung die wahren Kosten und die Kosten unter den geschätzten Raten; Grenzwahl und wahr beste markiert."""
    ordnung = list(np.argsort(wahr))
    x = [namen[i] for i in ordnung]
    fig = go.Figure()
    for a, i in enumerate(ordnung):
        fig.add_shape(type="line", x0=a, x1=a, y0=float(wahr[i]), y1=float(modell[i]), line=dict(color="rgba(128,128,128,0.45)", width=1))
    fig.add_trace(go.Scatter(x=x, y=[round(float(wahr[i]), 2) for i in ordnung], mode="markers", name="wahre Kosten",
                             marker=dict(symbol="line-ew", size=18, color=C.FARBE_WAHR, line=dict(width=3, color=C.FARBE_WAHR)),
                             hovertemplate="%{x}: wahr %{y}<extra></extra>"))
    farben = [C.FARBE_WAHL if i == wahl else C.FARBE_MODELL for i in ordnung]
    groessen = [14 if i == wahl else 9 for i in ordnung]
    fig.add_trace(go.Scatter(x=x, y=[round(float(modell[i]), 2) for i in ordnung], mode="markers", name="Kosten im geschätzten Modell (rot: Grenzwahl)",
                             marker=dict(color=farben, size=groessen), hovertemplate="%{x}: im Modell %{y}<extra></extra>"))
    if wahl != beste:
        fig.add_trace(go.Scatter(x=[namen[beste]], y=[round(float(modell[beste]), 2)], mode="markers", name="wahr beste im Modell",
                                 marker=dict(symbol="diamond-open", size=16, color=C.FARBE_BESTE, line=dict(width=2))))
    fig.update_yaxes(title_text="Kosten je Schicht")
    fig.update_xaxes(title_text="Verteilung (Einfahrt, Prüfung, Laderampe), nach wahren Kosten geordnet", categoryorder="array", categoryarray=x)
    return _fest(fig, 400)


def build_kurve(m: int, delta: int, gewaehlt):
    """Quote PGS(δ) über die Läufe je Verteilung, mit der Grenze (4 000 Datensätze) und je Punkt der Grenze auf denselben Datensätzen."""
    fig = go.Figure()
    grenze = 100 * E.grenz_quote(m, delta).wert
    punkte = [(k, E.echt(m, *k, delta)) for k in E.verfahren_schluessel(m)]
    for art, name, symbol, farbe in (("fest", "gleich verteilt", "circle", C.FARBE_MODELL), ("kn", "KN (n0 = 20; Läufe im Mittel je Verteilung)", "diamond", C.FARBE_KN)):
        teil = [(k, p) for k, p in punkte if k[0] == art]
        if not teil:
            continue
        x = [p.laeufe / E.K for _, p in teil]
        fig.add_trace(go.Scatter(x=[round(v, 1) for v in x], y=[round(100 * p.quote.wert, 2) for _, p in teil], mode="lines+markers" if art == "fest" else "markers",
                                 name=name, marker=dict(symbol=symbol, size=[15 if k == gewaehlt else 9 for k, _ in teil], color=farbe),
                                 error_y=dict(type="data", array=[round(200 * p.quote.se, 2) for _, p in teil], thickness=1, width=3),
                                 customdata=[[round(100 * p.grenze.wert, 2), p.quote.anzahl] for _, p in teil],
                                 hovertemplate="%{x} Läufe je Verteilung: %{y} %<br>Grenze auf denselben %{customdata[1]} Datensätzen: %{customdata[0]} %<extra></extra>"))
        fig.add_trace(go.Scatter(x=[round(v, 1) for v in x], y=[round(100 * p.grenze.wert, 2) for _, p in teil], mode="markers",
                                 name="Grenze auf denselben Datensätzen", showlegend=art == "fest", legendgroup="gleiche",
                                 marker=dict(symbol="line-ew", size=14, color=C.FARBE_GRENZE, line=dict(width=2, color=C.FARBE_GRENZE)), hoverinfo="skip"))
    fig.add_hline(y=round(grenze, 2), line=dict(color=C.FARBE_GRENZE, dash="dash"),
                  annotation_text=f"Grenze bei unendlich vielen Läufen: {anteil(grenze / 100)}", annotation_position="bottom right")
    werte = [100 * p.quote.wert for _, p in punkte] + [grenze]
    unten = max(0.0, min(werte) - 6.0)
    fig.update_yaxes(title_text=f"PGS({delta}) in %", range=[unten, min(101.5, max(werte) + 4.0)])
    if punkte:
        fig.update_xaxes(type="log", title_text="Läufe je Verteilung (logarithmisch)", tickvals=[10, 20, 50, 100, 200, 500, 1000])
    else:
        fig.update_xaxes(type="log", range=[1, 3], title_text="Läufe je Verteilung: für dieses m nicht gemessen")
    return _fest(fig, 380)


def build_mehrkosten(mk):
    """Anteil der Datensätze je gewählter Verteilung (unendlich viele Läufe), nach wahren Mehrkosten geordnet."""
    x = [f"{n} (+{zahl(e, 1)})" for n, e, _ in mk.anteile]
    y = [round(100 * a, 2) for _, _, a in mk.anteile]
    farben = [C.FARBE_BESTE if e < 1e-9 else (C.FARBE_MODELL if e < mk.schwelle - 1e-9 else C.FARBE_WAHL) for _, e, _ in mk.anteile]
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=farben, hovertemplate="%{x}: %{y} % der Datensätze<extra></extra>"))
    fig.update_yaxes(title_text="Anteil der Datensätze in %")
    fig.update_xaxes(title_text="gewählte Verteilung (wahre Mehrkosten je Schicht)", tickangle=-45)
    return _fest(fig, 340, legende=False)


def build_modell(vergleich, delta):
    namen = ["gegen die Wahrheit", "im geschätzten Modell"]
    werte = [vergleich.wahr, vergleich.im_modell]
    fig = go.Figure(go.Bar(x=[round(100 * v, 2) for v in werte], y=namen, orientation="h", marker_color=[C.FARBE_WAHL, C.FARBE_MODELL],
                           text=[anteil(v) for v in werte], textposition="inside", hovertemplate="%{y}: %{x} %<extra></extra>"))
    fig.update_xaxes(title_text=f"Wahl weniger als {delta} hinter der jeweils besten, in % ({ganz(vergleich.anzahl)} Datensätze)", range=[0, 100])
    return _fest(fig, 220, legende=False)


def build_verschiebung(namen, wahr, modell, wahl):
    ordnung = list(np.argsort(wahr))[:6]
    x = [namen[i] for i in ordnung]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=[round(float(wahr[i] - wahr.min()), 3) for i in ordnung], name="wahre Mehrkosten", marker_color=C.FARBE_WAHR))
    fig.add_trace(go.Bar(x=x, y=[round(float(modell[i] - modell[wahl]), 3) for i in ordnung], name="Rückstand im verschobenen Modell (0: gewählt)",
                         marker_color=C.FARBE_MODELL))
    fig.update_yaxes(title_text="Kosten je Schicht")
    fig.update_xaxes(title_text="die sechs wahr billigsten Verteilungen")
    fig.update_layout(barmode="group")
    return _fest(fig, 320)


def build_quellen(namen, quoten, gesamt, delta):
    x = list(namen) + ["alle vier (Gesamtgrenze)"]
    y = [100 * q for q in quoten] + [100 * gesamt]
    fig = go.Figure(go.Bar(x=x, y=[round(v, 2) for v in y], marker_color=[C.FARBE_MODELL] * len(namen) + [C.FARBE_GRENZE],
                           text=[anteil(v / 100) for v in y], textposition="outside", hovertemplate="%{x}: %{y} %<extra></extra>"))
    fig.update_yaxes(title_text=f"PGS({delta}) in %", range=[0, 112])
    fig.update_xaxes(title_text="nur diese Rate geschätzt, die anderen wahr")
    return _fest(fig, 330, legende=False)


def build_regeln(block, namen):
    """Änderung gegen die eingesetzten Schätzwerte in Punkten je Regel und Kennzahl."""
    fig = go.Figure()
    for kennzahl, label, farbe in (("pcs", "PCS", C.FARBE_WAHR), ("pgs2", "PGS(2)", C.FARBE_MODELL), ("pgs5", "PGS(5)", C.FARBE_KN)):
        fig.add_trace(go.Bar(x=[namen[r] for r in C.E4_REGELN], y=[round(block[r][kennzahl][1], 2) for r in C.E4_REGELN], name=label, marker_color=farbe,
                             error_y=dict(type="data", array=[round(2 * block[r][kennzahl][2], 2) for r in C.E4_REGELN], thickness=1, width=3),
                             hovertemplate="%{x}: %{y} Punkte<extra>" + label + "</extra>"))
    fig.update_yaxes(title_text="Änderung in Punkten gegen eingesetzte Schätzwerte")
    fig.update_layout(barmode="group")
    return _fest(fig, 340)


def build_familie(zelle):
    kanten = np.linspace(0.0, 1.0, 41)
    zaehl, _ = np.histogram(zelle.pcs, bins=kanten)
    mitte = (kanten[:-1] + kanten[1:]) / 2
    fig = go.Figure(go.Bar(x=[round(float(100 * v), 2) for v in mitte], y=[int(v) for v in zaehl], width=2.4, marker_color=C.FARBE_MODELL,
                           hovertemplate="PCS um %{x} %: %{y} Instanzen<extra></extra>"))
    for wert, text, dash, pos in ((zelle.median, "Median", "solid", "top right"), (zelle.q10, "10 %", "dot", "top left")):
        fig.add_vline(x=round(100 * wert, 2), line=dict(color=C.FARBE_WAHL, dash=dash), annotation_text=text, annotation_position=pos)
    fig.update_xaxes(title_text="PCS bei unendlich vielen Läufen, je Instanz in %", range=[-2, 103])
    fig.update_yaxes(title_text="Zahl der Instanzen")
    return _fest(fig, 330, legende=False)


def build_mix(anteile):
    """Auftragsmischungen einer Instanz: je Variante die Anteile der drei Auftragsarten."""
    anteile = np.asarray(anteile)
    x = [f"V{i}" for i in range(anteile.shape[0])]
    fig = go.Figure()
    for j, farbe in enumerate((C.FARBE_MODELL, C.FARBE_KN, C.FARBE_BESTE)):
        fig.add_trace(go.Bar(x=x, y=[round(float(v), 4) for v in anteile[:, j]], name=f"Auftragsart {j + 1}", marker_color=farbe))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="Anteil", range=[0, 1])
    fig.update_xaxes(title_text="Variante (V0 ist in Wahrheit die beste)")
    return _fest(fig, 280)
