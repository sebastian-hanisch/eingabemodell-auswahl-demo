"""Erzeugt die vorgerechneten Zahlen der Demo: data/ema_daten.json und data/ema_meta.npz.

    python tools/ema_make_data.py rechne --budget 420    # rechnet offene Teile, bis das Zeitbudget (s) erreicht ist; so oft aufrufen, bis nichts offen ist
    python tools/ema_make_data.py offen                  # zeigt, welche Teile fehlen
    python tools/ema_make_data.py bau                    # setzt aus den Teilen (data/teile/, nicht im Repo) die beiden Dateien zusammen
    python tools/ema_make_data.py --check                # prüft Form, Prüfsumme und rechnet eine kleine Teilmenge neu

Die Teile sind unabhängig voneinander (nur „meta“ braucht alle Entwurfspunkte, „regeln“ und „zuteilung“ brauchen „meta“). Ein Prozess, OMP_NUM_THREADS=1."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import ema_auswahl as AW  # noqa: E402
import ema_daten as D  # noqa: E402
import ema_ergebnisse as E  # noqa: E402
import ema_family as F  # noqa: E402
import ema_kette as KE  # noqa: E402
import ema_kn as KN  # noqa: E402
import ema_meta as M  # noqa: E402
import ema_regeln as RG  # noqa: E402
import ema_rng as R  # noqa: E402
import ema_schichten as S  # noqa: E402
import ema_vehikel as V  # noqa: E402

TEILE = ROOT / "data" / "teile"
DATEI = ROOT / "data" / "ema_daten.json"
META = ROOT / "data" / "ema_meta.npz"

MESS_SEED = 7101          # Datensätze, Schichten, Posterior-Ziehungen
ENTWURF_SEED = 7102       # Entwurfspunkte des Ersatzmodells
ABSTIMM_SEED = 7103       # Auswahl der festen Aufteilung (getrennt von der Messung)
M_WERTE = (50, 100, 200, 500, 1000, 2000)
DATENSAETZE = 4000
ENTWURF = 2000
POSTERIOR_B = 1000
ZUTEIL_M = (100, 500, 2000)
ZUTEIL_DATENSAETZE = 20_000
ZUTEIL_ABSTIMMEN = 10_000
ZUTEIL_DELTA = 2.0
KN_N0 = 20
FAM_ZELLEN = tuple((h, m) for h in (0.25, 0.5, 1.0) for m in (100, 500))
FAM_INSTANZEN, FAM_DATENSAETZE, FAM_B, FAM_G = 60, 500, 500, 0.05


def verteilungen():
    return V.verteilungen(15)


def speichere(name, **arrays):
    TEILE.mkdir(parents=True, exist_ok=True)
    tmp = TEILE / f"{name}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.replace(TEILE / f"{name}.npz")


def lade(name):
    return np.load(TEILE / f"{name}.npz")


def schaetzwerte(m, anzahl=DATENSAETZE):
    return D.datensaetze(MESS_SEED, m, anzahl)


# --- Teile -------------------------------------------------------------------------------------------------------------------------------------

def teil_entwurf(i):
    punkte = M.entwurfspunkte(ENTWURF_SEED, ENTWURF)[i * 500:(i + 1) * 500]
    speichere(f"entwurf_{i}", raten=punkte, kosten=KE.kosten_matrix(verteilungen(), punkte))


def teil_grenze(m, a):
    raten = schaetzwerte(m)[a:a + 1000]
    speichere(f"grenze_{m}_{a}", raten=raten, kosten=KE.kosten_matrix(verteilungen(), raten))


def grenz_kosten(m):
    return np.concatenate([lade(f"grenze_{m}_{a}")["kosten"] for a in range(0, DATENSAETZE, 1000)])


def quelle_fuer(m, raten):
    return S.SchichtQuelle(raten, verteilungen(), seed=MESS_SEED, schluessel=m)


def echt_fest(m, d0, d1, stufen, raten):
    """Gleich verteiltes Budget auf den Datensätzen d0 .. d1−1: je Stufe Wahl und „sicher“."""
    q = quelle_fuer(m, raten)
    aus = AW.gleich_verteilt(q, d1 - d0, 15, stufen, wdh0=d0, tie_seed=MESS_SEED)
    z = AW.z_bonferroni(15)
    return {n: (wahl, AW.sicher(mittel, var, n, wahl, z)) for n, (wahl, mittel, var) in aus.items()}


def echt_kn(m, delta, d0, d1, raten):
    q = quelle_fuer(m, raten)
    e = KN.kn(q, d1 - d0, 15, float(delta), KN_N0, wdh0=d0, tie_seed=MESS_SEED)
    return e


def stufen_fuer(m, d0):
    return (10, 20, 50, 100, 200, 500, 1000) if (m == 500 and d0 < 1000) else (10, 20, 50, 100)


def teil_fest(m, d0):
    aus = echt_fest(m, d0, d0 + 250, stufen_fuer(m, d0), schaetzwerte(m))
    arrays = {}
    for n, (wahl, sich) in aus.items():
        arrays[f"wahl_{n}"], arrays[f"sicher_{n}"] = wahl, sich
    speichere(f"fest_{m}_{d0}", **arrays)


def kn_stueck(delta):
    return 500 if delta == 5 else 250


def teil_kn(m, delta, d0):
    e = echt_kn(m, delta, d0, d0 + kn_stueck(delta), schaetzwerte(m))
    speichere(f"kn_{m}_{delta}_{d0}", wahl=e.wahl, laeufe=e.laeufe, abgeschnitten=e.abgeschnitten)


def teil_quellen():
    """Nur eine Rate geschätzt: Die Kosten hängen dann nur an einer Zahl. Je Quelle Tschebyschow-Interpolation von ln Kosten in ln Rate
    (40 Stützstellen, exakt gerechnet); Gegenprobe an 25 weiteren Stellen gegen die exakte Kette."""
    vert = verteilungen()
    arrays = {}
    schaetz = {m: schaetzwerte(m) for m in M_WERTE}
    fehler = 0.0
    for j in range(4):
        z_alle = np.concatenate([np.log(schaetz[m][:, j] / D.WAHR[j]) for m in M_WERTE])
        grenze = 1.02 * float(np.abs(z_alle).max())
        knoten = grenze * np.cos(np.pi * (np.arange(40) + 0.5) / 40)
        raten = np.tile(D.WAHR, (40, 1))
        raten[:, j] = D.WAHR[j] * np.exp(knoten)
        ln_k = np.log(KE.kosten_matrix(vert, raten))
        koeff = np.polynomial.chebyshev.chebfit(knoten / grenze, ln_k, 39)
        probe = grenze * (2.0 * R.uniform_bei(R.strom_start(ENTWURF_SEED, 58, j), np.arange(25)) - 1.0)
        raten_p = np.tile(D.WAHR, (25, 1))
        raten_p[:, j] = D.WAHR[j] * np.exp(probe)
        interp = np.exp(np.polynomial.chebyshev.chebval(probe / grenze, koeff).T)
        fehler = max(fehler, float(np.abs(interp - KE.kosten_matrix(vert, raten_p)).max()))
        for m in M_WERTE:
            z = np.log(schaetz[m][:, j] / D.WAHR[j])
            kosten = np.exp(np.polynomial.chebyshev.chebval(z / grenze, koeff).T)
            arrays[f"wahl_{m}_{j}"] = kosten.argmin(axis=1)
            sortiert = np.sort(kosten, axis=1)
            arrays[f"abstand_{m}_{j}"] = sortiert[:, 1] - sortiert[:, 0]
    speichere("quellen", fehler=np.array(fehler), **arrays)
    print(f"  Interpolationsfehler (Kosten) an 100 Probestellen höchstens {fehler:.2e}", flush=True)


def teil_meta():
    raten = np.concatenate([lade(f"entwurf_{i}")["raten"] for i in range(4)])
    kosten = np.concatenate([lade(f"entwurf_{i}")["kosten"] for i in range(4)])
    speichere("meta", koeff=M.anpassen(raten, kosten))


def teil_meta_pruefung():
    """Das Ersatzmodell gegen **alle** exakten Messdatensätze (nicht im Entwurf)."""
    koeff = lade("meta")["koeff"]
    wahr = E.wahre_kosten()
    arrays = {}
    for m in M_WERTE:
        exakt = grenz_kosten(m)
        raten = np.concatenate([lade(f"grenze_{m}_{a}")["raten"] for a in range(0, DATENSAETZE, 1000)])
        vor = M.vorhersage(raten, koeff)
        w_e, w_v = exakt.argmin(axis=1), vor.argmin(axis=1)
        gut_e = wahr[w_e] - wahr.min() < 2.0
        gut_v = wahr[w_v] - wahr.min() < 2.0
        fehler = np.abs(vor - exakt)
        nah = exakt <= exakt.min(axis=1, keepdims=True) + 10.0
        arrays[f"m{m}"] = np.array([np.mean(w_e == w_v), np.mean(gut_e == gut_v), np.median(fehler[nah]), np.quantile(fehler[nah], 0.99)])
        print(f"  m={m}: gleiche Wahl {arrays[f'm{m}'][0]:.4f}, gleiches PGS(2)-Urteil {arrays[f'm{m}'][1]:.4f}, Fehler 99 % {arrays[f'm{m}'][3]:.3f}")
    speichere("meta_pruefung", **arrays)


def regel_wahlen(m, koeff, d0, d1, raten):
    """Wahlen der vier Regeln für die Datensätze d0 .. d1−1 (Spalten: RG.REGELN)."""
    aus = np.empty((d1 - d0, 4), dtype=np.int64)
    aus[:, 0] = M.vorhersage(raten[d0:d1], koeff).argmin(axis=1)
    for z, d in enumerate(range(d0, d1)):
        ziehungen = RG.posterior_ziehungen(raten[d], m, MESS_SEED, d, POSTERIOR_B)
        f = M.vorhersage(ziehungen, koeff)
        aus[z, 1] = RG.regel_haeufigste_beste(f)
        aus[z, 2] = RG.regel_median(f)
        aus[z, 3] = RG.regel_quantil(f, 0.95)
    return aus


def teil_regeln(m, a):
    koeff = lade("meta")["koeff"]
    speichere(f"regeln_{m}_{a}", wahl=regel_wahlen(m, koeff, a, a + 1000, schaetzwerte(m)))


def teil_familie_regeln():
    """Die drei Posterior-Regeln im zweiten Beispiel (PCS), sechs Zellen: Änderung der mittleren PCS in Punkten gegen die eingesetzten Schätzwerte."""
    inst = F.instanzen(MESS_SEED, FAM_INSTANZEN)
    namen = RG.REGELN[1:]
    mittel = np.zeros((len(FAM_ZELLEN), 3))
    groesste = np.zeros((len(FAM_ZELLEN), 3))
    basis = np.zeros(len(FAM_ZELLEN))
    for z, (h, m) in enumerate(FAM_ZELLEN):
        lam, theta = F.datensaetze(MESS_SEED, m, FAM_DATENSAETZE)
        g = FAM_G * F.DURCHLAUFZEIT_WAHR
        anteile = np.concatenate([F.mix(h, inst.w[i]) for i in range(FAM_INSTANZEN)])
        c = np.concatenate([F.zuschlaege("ungünstig", g, inst.e[i]) for i in range(FAM_INSTANZEN)])
        richtig = np.zeros((4, FAM_INSTANZEN))
        for d in range(FAM_DATENSAETZE):
            start = R.strom_start(MESS_SEED, RG.ZWECK_POSTERIOR, 1000 + m, d, np.arange(FAM_B)[:, None], np.arange(4)[None, :])
            gam = RG.gamma_ziehungen(start, float(m)) / m
            lam_z = lam[d] * gam[:, 0]                       # Rate λ: Schätzer · G/m
            theta_z = theta[d] / gam[:, 1:]                  # Mittel θ: Rate 1/θ hat den Posterior (1/θ̂) · G/m
            plug, _ = F.pk_wert(lam[d:d + 1], anteile, theta[d:d + 1], c)
            plug_rho = lam[d] * (theta[d] @ anteile.T)
            kosten, rho = F.pk_wert(lam_z, anteile, theta_z, c)
            kosten = kosten.reshape(FAM_B, FAM_INSTANZEN, F.K)
            plug = plug.reshape(FAM_INSTANZEN, F.K)
            je = kosten.argmin(axis=2)                       # (B, I)
            ohne = ~np.isfinite(kosten).any(axis=2)
            if ohne.any():
                bs, ins = np.nonzero(ohne)
                for b, i in zip(bs, ins):
                    je[b, i] = F.ersatzregel(rho.reshape(FAM_B, FAM_INSTANZEN, F.K)[b, i][None], c.reshape(FAM_INSTANZEN, F.K)[i])[0]
            haeufig = np.stack([(je == v).sum(axis=0) for v in range(F.K)], axis=1).argmax(axis=1)
            with np.errstate(invalid="ignore"):
                med = np.nan_to_num(np.median(kosten, axis=0), nan=np.inf, posinf=np.inf)
                q95 = np.nan_to_num(np.quantile(kosten, 0.95, axis=0, method="higher"), nan=np.inf, posinf=np.inf)
            w_plug = plug.argmin(axis=1)
            w_med = med.argmin(axis=1)
            w_q = q95.argmin(axis=1)
            for i in range(FAM_INSTANZEN):
                sl = slice(i * F.K, (i + 1) * F.K)
                if not np.isfinite(plug[i]).any():
                    w_plug[i] = F.ersatzregel(plug_rho[sl][None], c[sl])[0]
                for arr, feld in ((w_med, med), (w_q, q95)):
                    if not np.isfinite(feld[i]).any():
                        arr[i] = w_plug[i]
            for r, w in enumerate((w_plug, haeufig, w_med, w_q)):
                richtig[r] += w == 0
        pcs = richtig / FAM_DATENSAETZE
        basis[z] = pcs[0].mean()
        mittel[z] = 100 * (pcs[1:] - pcs[0]).mean(axis=1)
        groesste[z] = 100 * (pcs[1:] - pcs[0]).max(axis=1)
        print(f"  h={h} m={m}: eingesetzt PCS {basis[z]:.3f}; Änderung " + ", ".join(f"{n} {v:+.1f}" for n, v in zip(namen, mittel[z])), flush=True)
    speichere("familie_regeln", mittel=mittel, groesste=groesste, basis=basis)


def zuteilung_rechnen(m, koeff, anzahl, seed, fest_anteil=None, abstimm_anzahl=ZUTEIL_ABSTIMMEN):
    """Die Aufteilungen der 4m Beobachtungen auf die vier Quellen. fest_anteil: feste Aufteilung in Zehnteln; None: auf ABSTIMM_SEED ausgesucht."""
    gesamt = 4 * m
    pilot, schritt = m // 2, m // 4                          # Pilot m/2 je Quelle, Rest 2m in 8 Schritten
    wahr = E.wahre_kosten()
    gitter_fest = RG.kompositionen(10, 4, 1, 7)

    def summen(sd, n):
        stufen = sorted({pilot + a * schritt for a in range(9)} | {gesamt * c // 10 for c in range(1, 8)})
        teile = []
        for a in range(0, n, 2000):
            starts = D.datensatz_starts(sd, min(2000, n - a), a)
            teile.append(D.exponential_summen(starts, stufen))
        return np.concatenate(teile), {s: i for i, s in enumerate(stufen)}

    def wahl_fuer(summe, index, anzahlen):
        """anzahlen: (4,) oder (n, 4) Beobachtungen je Quelle."""
        anzahlen = np.broadcast_to(anzahlen, (summe.shape[0], 4))
        spalte = np.vectorize(index.__getitem__)(anzahlen)
        s = np.take_along_axis(summe, spalte[:, :, None], axis=2)[:, :, 0]
        raten = D.raten_schaetzen(anzahlen, s)
        return M.vorhersage(raten, koeff).argmin(axis=1), raten

    if fest_anteil is None:
        s_ab, idx_ab = summen(ABSTIMM_SEED, abstimm_anzahl)
        werte = []
        for c in gitter_fest:
            w, _ = wahl_fuer(s_ab, idx_ab, gesamt * c // 10)
            werte.append(float(np.mean(wahr[w] - wahr.min() < 2.0)))
        fest_anteil = gitter_fest[int(np.argmax(werte))]
    summe, index = summen(seed, anzahl)
    wahlen = {}
    wahlen["gleich"], _ = wahl_fuer(summe, index, np.full(4, m))
    _, pilot_raten = wahl_fuer(summe, index, np.full(4, pilot))
    f_p = M.vorhersage(pilot_raten, koeff)
    g_p = M.gradienten(pilot_raten, koeff)
    gitter = RG.kompositionen(8)
    zu = RG.zuteilen(f_p, g_p, pilot, schritt, gitter, ZUTEIL_DELTA)
    wahlen["pilot"], _ = wahl_fuer(summe, index, pilot + schritt * zu)
    zo = RG.zuteilen(M.vorhersage(D.WAHR[None], koeff), M.gradienten(D.WAHR[None], koeff), pilot, schritt, gitter, ZUTEIL_DELTA)[0]
    wahlen["orakel"], _ = wahl_fuer(summe, index, pilot + schritt * zo)
    wahlen["fest"], _ = wahl_fuer(summe, index, gesamt * np.asarray(fest_anteil) // 10)
    anteile = {"gleich": np.full(4, 0.25), "pilot": (pilot + schritt * zu).mean(axis=0) / gesamt, "orakel": (pilot + schritt * zo) / gesamt,
               "fest": np.asarray(fest_anteil) / 10}
    return wahlen, anteile, np.asarray(fest_anteil)


def teil_zuteilung(m):
    koeff = lade("meta")["koeff"]
    wahlen, anteile, fest = zuteilung_rechnen(m, koeff, ZUTEIL_DATENSAETZE, MESS_SEED)
    speichere(f"zuteilung_{m}", fest=fest, **{f"wahl_{k}": v for k, v in wahlen.items()}, **{f"anteil_{k}": v for k, v in anteile.items()})


# --- Aufgabenliste -----------------------------------------------------------------------------------------------------------------------------

def aufgaben():
    liste = [(f"entwurf_{i}", teil_entwurf, (i,)) for i in range(4)]
    liste += [(f"grenze_{m}_{a}", teil_grenze, (m, a)) for m in M_WERTE for a in range(0, DATENSAETZE, 1000)]
    liste += [("meta", teil_meta, ()), ("quellen", teil_quellen, ()), ("meta_pruefung", teil_meta_pruefung, ())]
    liste += [(f"regeln_{m}_{a}", teil_regeln, (m, a)) for m in M_WERTE for a in range(0, DATENSAETZE, 1000)]
    liste += [(f"zuteilung_{m}", teil_zuteilung, (m,)) for m in ZUTEIL_M]
    liste += [("familie_regeln", teil_familie_regeln, ())]
    liste += [(f"fest_{m}_{d0}", teil_fest, (m, d0)) for m in E.ECHTE_M for d0 in range(0, 2000, 250)]
    liste += [(f"kn_{m}_{delta}_{d0}", teil_kn, (m, delta, d0)) for m in E.ECHTE_M for delta, n in ((5, 2000), (2, 1000)) for d0 in range(0, n, kn_stueck(delta))]
    return liste


def offen():
    return [a for a in aufgaben() if not (TEILE / f"{a[0]}.npz").exists()]


def rechne(budget, muster=""):
    start = time.time()
    dauer = {}
    for name, f, args in offen():
        if muster and not name.startswith(muster):
            continue
        art = f.__name__
        if time.time() - start + 1.15 * dauer.get(art, 0.0) > budget:
            break
        t = time.time()
        f(*args)
        dauer[art] = time.time() - t
        print(f"{name}: {dauer[art]:.0f} s (gesamt {time.time() - start:.0f} s)", flush=True)
    print(f"offen: {len(offen())} Teile")


# --- Zusammenbau --------------------------------------------------------------------------------------------------------------------------------

def _quoten_block(wahlen, basis):
    """PCS, PGS(2), PGS(5) und die gepaarte Änderung gegen `basis` in Punkten mit Standardfehler."""
    aus = {}
    for kennzahl, delta in (("pcs", None), ("pgs2", 2), ("pgs5", 5)):
        t, tb = E.treffer(wahlen, delta).astype(float), E.treffer(basis, delta).astype(float)
        d = t - tb
        aus[kennzahl] = [round(float(t.mean()), 6), round(float(100 * d.mean()), 4), round(float(100 * d.std(ddof=1) / np.sqrt(d.size)), 4)]
    return aus


def bauen():
    fehlt = offen()
    if fehlt:
        raise SystemExit(f"es fehlen {len(fehlt)} Teile, zuerst: python tools/ema_make_data.py rechne")
    wahr = E.wahre_kosten()
    w = {"grenze": {}, "echt": {}, "quellen": {}, "zuteilung": {}, "regeln": {}, "regeln_probe": {}, "meta_pruefung": {}, "echt_probe": {}}
    grenz_wahl, kosten = {}, {}
    for m in M_WERTE:
        kosten[m] = grenz_kosten(m)
        grenz_wahl[m] = kosten[m].argmin(axis=1)
        w["grenze"][str(m)] = E.kodieren(grenz_wahl[m])
    for m in E.ECHTE_M:
        zelle = {"fest": {}, "kn": {}}
        stufen = stufen_fuer(m, 0)
        for n in stufen:
            ds = [d0 for d0 in range(0, 2000, 250) if n in stufen_fuer(m, d0)]
            wahl = np.concatenate([lade(f"fest_{m}_{d0}")[f"wahl_{n}"] for d0 in ds])
            sich = np.concatenate([lade(f"fest_{m}_{d0}")[f"sicher_{n}"] for d0 in ds])
            zelle["fest"][str(n)] = {"wahl": E.kodieren(wahl), "sicher": E.bits(sich), "laeufe": 15 * n}
        for delta, anzahl in ((5, 2000), (2, 1000)):
            teile = [lade(f"kn_{m}_{delta}_{d0}") for d0 in range(0, anzahl, kn_stueck(delta))]
            wahl = np.concatenate([t["wahl"] for t in teile])
            laeufe = np.concatenate([t["laeufe"] for t in teile])
            zelle["kn"][str(delta)] = {"wahl": E.kodieren(wahl), "laeufe": round(float(laeufe.mean()), 1), "laeufe_median": float(np.median(laeufe)),
                                       "laeufe_q90": float(np.quantile(laeufe, 0.9)),
                                       "abgeschnitten": int(sum(int(t["abgeschnitten"].sum()) for t in teile))}
        for art in zelle:
            for key, z in zelle[art].items():
                wahl = E.dekodieren(z["wahl"])
                abstand = AW.abstand_zur_besten(kosten[m][: wahl.size], wahl)
                z["modell_gut2"] = E.bits(abstand < 2.0)
                z["modell_gut5"] = E.bits(abstand < 5.0)
                z["modell_beste"] = round(float(np.mean(wahl == grenz_wahl[m][: wahl.size])), 6)
        w["echt"][str(m)] = zelle
    q = lade("quellen")
    for m in M_WERTE:
        w["quellen"][str(m)] = {str(j): E.kodieren(q[f"wahl_{m}_{j}"]) for j in range(4)}
    w["quellen_fehler"] = float(f"{float(q['fehler']):.3g}")
    for m in ZUTEIL_M:
        z = lade(f"zuteilung_{m}")
        eintrag = {"fest_zehntel": [int(v) for v in z["fest"]], "datensaetze": ZUTEIL_DATENSAETZE, "varianten": {}}
        for name in ("gleich", "pilot", "orakel", "fest"):
            block = _quoten_block(z[f"wahl_{name}"], z["wahl_gleich"])
            block["anteile"] = [round(float(v), 4) for v in z[f"anteil_{name}"]]
            eintrag["varianten"][name] = block
        w["zuteilung"][str(m)] = eintrag
    for m in M_WERTE:
        wahl = np.concatenate([lade(f"regeln_{m}_{a}")["wahl"] for a in range(0, DATENSAETZE, 1000)])
        block = {name: _quoten_block(wahl[:, r], wahl[:, 0]) for r, name in enumerate(RG.REGELN)}
        exakt = grenz_wahl[m]
        block["exakt"] = _quoten_block(exakt, wahl[:, 0])
        w["regeln"][str(m)] = block
        w["regeln_probe"][str(m)] = [E.kodieren(wahl[:100, r]) for r in range(4)]
        p = lade("meta_pruefung")[f"m{m}"]
        w["meta_pruefung"][str(m)] = {"gleiche_wahl": round(float(p[0]), 5), "gleiches_pgs2": round(float(p[1]), 5),
                                      "fehler_median": round(float(p[2]), 4), "fehler_q99": round(float(p[3]), 4)}
    fr = lade("familie_regeln")
    w["familie_regeln"] = {"zellen": [list(z) for z in FAM_ZELLEN], "regeln": list(RG.REGELN[1:]),
                           "mittel": [[round(float(v), 2) for v in z] for z in fr["mittel"]],
                           "groesste": [[round(float(v), 2) for v in z] for z in fr["groesste"]],
                           "basis": [round(float(v), 4) for v in fr["basis"]], "instanzen": FAM_INSTANZEN, "datensaetze": FAM_DATENSAETZE}
    w["wahr_kosten"] = [round(float(v), 6) for v in wahr]
    inhalt = {"form": {"m_werte": list(M_WERTE), "datensaetze": DATENSAETZE, "k": 15, "posterior": POSTERIOR_B, "kn_n0": KN_N0},
              "seeds": {"messung": MESS_SEED, "entwurf": ENTWURF_SEED, "abstimmen": ABSTIMM_SEED},
              "pruefsumme": E.pruefsumme(w), "werte": w}
    DATEI.write_bytes((json.dumps(inhalt, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8"))
    np.savez_compressed(META, koeff=lade("meta")["koeff"])
    print(f"geschrieben: {DATEI} ({DATEI.stat().st_size / 1e6:.2f} MB), {META} ({META.stat().st_size / 1e6:.2f} MB)")


# --- Prüfung -------------------------------------------------------------------------------------------------------------------------------------

def pruefen(je_m: int = 50) -> list:
    """Form, Prüfsumme und eine kleine neu gerechnete Teilmenge; gibt die Liste der Fehler zurück."""
    inhalt = json.loads(DATEI.read_text(encoding="utf-8"))
    w = inhalt["werte"]
    fehler = []
    if inhalt["pruefsumme"] != E.pruefsumme(w):
        fehler.append("Prüfsumme passt nicht")
    for m in M_WERTE:
        if len(w["grenze"][str(m)]) != DATENSAETZE:
            fehler.append(f"Grenze m={m}: falsche Länge")
        alle = D.datensaetze(MESS_SEED, m, DATENSAETZE) if m <= 200 else None
        stellen = np.arange(0, DATENSAETZE, DATENSAETZE // je_m)[:je_m]
        raten = alle[stellen] if alle is not None else np.concatenate([D.datensaetze(MESS_SEED, m, 1, int(d)) for d in stellen])
        kosten = KE.kosten_matrix(verteilungen(), raten)
        gespeichert = E.dekodieren(w["grenze"][str(m)])[stellen]
        schlecht = int(np.sum(AW.abstand_zur_besten(kosten, gespeichert) > 1e-6))
        if schlecht:
            fehler.append(f"Grenze m={m}: {schlecht} von {len(stellen)} Datensätzen neu gerechnet anders")
        for j in range(4):                                    # Quellen: exakte Kette statt Interpolation
            teil = np.tile(D.WAHR, (4, 1))
            teil[:, j] = raten[:4, j]
            k_q = KE.kosten_matrix(verteilungen(), teil)
            if np.any(AW.abstand_zur_besten(k_q, E.dekodieren(w["quellen"][str(m)][str(j)])[stellen[:4]]) > 1e-6):
                fehler.append(f"Quellen m={m}, Quelle {j}: Wahl weicht von der exakten Kette ab")
    for m in E.ECHTE_M:
        raten = D.datensaetze(MESS_SEED, m, 20)
        aus = echt_fest(m, 0, 20, (10, 20), raten)
        for n in (10, 20):
            if E.kodieren(aus[n][0]) != w["echt"][str(m)]["fest"][str(n)]["wahl"][:20]:
                fehler.append(f"gleich verteilt m={m}, n={n}: die ersten 20 Wahlen weichen ab")
        e = echt_kn(m, 5, 0, 3, raten)
        if E.kodieren(e.wahl) != w["echt"][str(m)]["kn"]["5"]["wahl"][:3]:
            fehler.append(f"KN delta=5, m={m}: die ersten 3 Wahlen weichen ab")
    koeff = np.load(META)["koeff"]
    probe = regel_wahlen(100, koeff, 0, 25, D.datensaetze(MESS_SEED, 100, 25))
    for r in range(4):
        if sum(a != b for a, b in zip(E.kodieren(probe[:, r]), w["regeln_probe"]["100"][r][:25])) > 1:
            fehler.append(f"Regel {RG.REGELN[r]}: mehr als eine der ersten 25 Wahlen weicht ab")
    z = w["zuteilung"]["100"]
    wahlen, _, _ = zuteilung_rechnen(100, koeff, ZUTEIL_DATENSAETZE, MESS_SEED, fest_anteil=z["fest_zehntel"])
    for name, wahl in wahlen.items():
        for kennzahl, delta in (("pcs", None), ("pgs2", 2), ("pgs5", 5)):
            if abs(float(E.treffer(wahl, delta).mean()) - z["varianten"][name][kennzahl][0]) > 5e-4:
                fehler.append(f"Zuteilung m=100, {name}, {kennzahl}: weicht ab")
    return fehler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("befehl", nargs="?", choices=("rechne", "offen", "bau"))
    p.add_argument("--budget", type=float, default=420.0)
    p.add_argument("--muster", default="")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        t = time.time()
        fehler = pruefen()
        for f in fehler:
            print("FEHLER:", f)
        print(f"{'OK' if not fehler else 'NICHT OK'}: {len(fehler)} Fehler [{time.time() - t:.0f} s]")
        raise SystemExit(1 if fehler else 0)
    if a.befehl == "rechne":
        rechne(a.budget, a.muster)
    elif a.befehl == "offen":
        for name, _, _ in offen():
            print(name)
        print(len(offen()), "offen")
    elif a.befehl == "bau":
        bauen()
    else:
        p.print_help()


if __name__ == "__main__":
    main()
