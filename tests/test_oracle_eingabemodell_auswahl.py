"""Orakel gegen die Definition: jede Kerngröße über einen unabhängigen Rechenweg.

* Exakte Kette: eigener Aufbau der Generatormatrix (Schleife über die Zustände) und `scipy.sparse.linalg.expm_multiply` statt Uniformisierung.
* Grenzwahl: eigene Ereignissimulation (Sprungkette, nicht Uniformisierung, numpy-Generator) unter den geschätzten Raten.
* Pollaczek-Khinchine: Lindley-Rekursion und die M/M/1-Formel.
* Linearer Zwei-Varianten-Fall: die geschlossene Formel Φ(g / √(Δb²σ²/m + 2σ_s²/N)).
* Schätzer und Posterior: inverse Gammaverteilung, numerisch normierter Posterior.
* Regeln, Zielwert der Zuteilregel, „sicher“ und gleich verteiltes Budget: naive Schleifen."""

import math

import numpy as np
import pytest

import ema_auswahl as AW
import ema_daten as D
import ema_family as F
import ema_kette as KE
import ema_quellen as Q
import ema_regeln as RG
import ema_vehikel as V

scipy_sparse = pytest.importorskip("scipy.sparse")
from scipy import stats  # noqa: E402
from scipy.sparse.linalg import expm_multiply  # noqa: E402


def _generator(s, raten):
    """Generatormatrix und Kostenrate je Zustand, Zustand für Zustand aus der Modellbeschreibung."""
    lam, m1, m2, m3 = raten
    zustaende = [(a, b, c) for a in range(13) for b in range(9) for c in range(9)]
    nummer = {z: i for i, z in enumerate(zustaende)}
    zeilen, spalten, werte, kosten = [], [], [], []
    for z in zustaende:
        a, b, c = z
        uebergaenge = []
        if a < 12:
            uebergaenge.append(((a + 1, b, c), lam))
        aktiv1 = min(a, s[0], 8 - b)                       # Stufe 1 beginnt nur mit freiem Platz dahinter
        if aktiv1:
            uebergaenge.append(((a - 1, b + 1, c), aktiv1 * m1))
        aktiv2 = min(b, s[1], 8 - c)
        if aktiv2:
            uebergaenge.append(((a, b - 1, c + 1), aktiv2 * m2))
        if min(c, s[2]):
            uebergaenge.append(((a, b, c - 1), min(c, s[2]) * m3))
        gesamt = 0.0
        for ziel, rate in uebergaenge:
            zeilen.append(nummer[z]), spalten.append(nummer[ziel]), werte.append(rate)
            gesamt += rate
        zeilen.append(nummer[z]), spalten.append(nummer[z]), werte.append(-gesamt)
        kosten.append(a + b + c + (3.0 * lam if a == 12 else 0.0))
    n = len(zustaende)
    return scipy_sparse.csr_matrix((werte, (zeilen, spalten)), shape=(n, n)), np.array(kosten)


def _kosten_per_expm(s, raten, T=8.0):
    """∫0^T p(t)·c dt über die erweiterte Matrix [[Qᵀ, 0], [cᵀ, 0]]."""
    q, c = _generator(s, raten)
    n = q.shape[0]
    a = scipy_sparse.bmat([[q.T, None], [scipy_sparse.csr_matrix(c[None, :]), scipy_sparse.csr_matrix((1, 1))]], format="csr")
    start = np.zeros(n + 1)
    start[0] = 1.0
    return expm_multiply(a * T, start)[-1]


@pytest.mark.parametrize("s,raten", [((3, 3, 4), (18.0, 12.0, 8.0, 6.0)), ((2, 3, 5), (19.7, 11.2, 8.9, 5.5)), ((4, 2, 4), (15.9, 13.1, 7.3, 6.6))])
def test_exakte_kette_gegen_matrixexponential(s, raten):
    assert KE.kosten_matrix([s], np.array([raten]))[0, 0] == pytest.approx(_kosten_per_expm(s, raten), rel=1e-8)


def _schichten_sprungkette(s, raten, anzahl, rng, T=8.0):
    """Eigene Simulation: Wartezeit bis zum nächsten echten Ereignis ~ Exp(Gesamtrate), Art nach den Anteilen (ohne Uniformisierung)."""
    lam, m1, m2, m3 = raten
    n1 = np.zeros(anzahl, int)
    n2 = np.zeros(anzahl, int)
    n3 = np.zeros(anzahl, int)
    t = np.zeros(anzahl)
    kosten = np.zeros(anzahl)
    offen = np.arange(anzahl)
    while offen.size:
        a, b, c = n1[offen], n2[offen], n3[offen]
        r = np.stack([np.full(offen.size, lam), np.minimum(np.minimum(a, s[0]), 8 - b) * m1, np.minimum(np.minimum(b, s[1]), 8 - c) * m2, np.minimum(c, s[2]) * m3])
        kum = np.cumsum(r, axis=0)
        dt = rng.exponential(size=offen.size) / kum[-1]
        kosten[offen] += (a + b + c) * np.minimum(dt, T - t[offen])
        t[offen] += dt
        gilt = t[offen] < T
        art = (rng.random(offen.size) * kum[-1] >= kum).sum(axis=0)
        an = gilt & (art == 0)
        voll = an & (a >= 12)
        kosten[offen] += 3.0 * voll
        n1[offen] += (an & ~voll).astype(int) - (gilt & (art == 1))
        n2[offen] += (gilt & (art == 1)).astype(int) - (gilt & (art == 2))
        n3[offen] += (gilt & (art == 2)).astype(int) - (gilt & (art == 3))
        offen = offen[gilt]
    return kosten


def test_grenzwahl_eines_datensatzes_gegen_frische_schichten_einer_eigenen_simulation():
    """Unter den geschätzten Raten eines Datensatzes stimmen die Mittel vieler Schichten mit der exakten Kette überein; wo die Grenzwahl deutlich
    vorn liegt, wählen die Schichten dieselbe Verteilung."""
    raten = D.datensaetze(11, 100, 1)[0]
    vert = V.verteilungen(15)
    modell = KE.kosten_matrix(vert, raten[None, :])[0]
    ordnung = np.argsort(modell)
    rng = np.random.default_rng(5)
    anzahl = 20_000
    mittel = {}
    for i in ordnung[:4]:
        k = _schichten_sprungkette(vert[i], raten, anzahl, rng)
        se = k.std(ddof=1) / math.sqrt(anzahl)
        assert abs(k.mean() - modell[i]) < 4.5 * se, (vert[i], k.mean(), modell[i], se)
        mittel[i] = (k.mean(), se)
    vorsprung = modell[ordnung[1]] - modell[ordnung[0]]
    se_diff = math.hypot(mittel[ordnung[0]][1], mittel[ordnung[1]][1])
    if vorsprung > 4 * se_diff:
        assert min(mittel, key=lambda i: mittel[i][0]) == AW.grenzwahl(modell)
    assert min(mittel, key=lambda i: mittel[i][0]) in ordnung[:4]


def _lindley_misch(anteile, theta, lam, n, rng, wiederholungen=400, warmlauf=2000):
    """Mittlere Durchlaufzeit (Warten + Bedienen) einer M/G/1-Station mit hyperexponentieller Bedienung per Lindley-Rekursion."""
    w = np.zeros(wiederholungen)
    summe = np.zeros(wiederholungen)
    kum = np.cumsum(anteile)
    for i in range(warmlauf + n):
        art = np.minimum(np.searchsorted(kum, rng.random(wiederholungen)), len(anteile) - 1)
        s = rng.exponential(size=wiederholungen) * np.asarray(theta)[art]
        if i >= warmlauf:
            summe += w + s
        w = np.maximum(w + s - rng.exponential(size=wiederholungen) / lam, 0.0)
    return summe / n


def test_pollaczek_khinchine_gegen_lindley_und_mm1():
    anteile, theta, lam = [0.5, 0.3, 0.2], [0.4, 0.9, 0.6], 0.9
    kosten, rho = F.pk_wert([lam], np.array([anteile]), [theta], [0.0])
    sim = _lindley_misch(anteile, theta, lam, 4000, np.random.default_rng(2))
    se = sim.std(ddof=1) / math.sqrt(sim.size)
    assert rho[0, 0] == pytest.approx(lam * sum(a * t for a, t in zip(anteile, theta)))
    assert abs(sim.mean() - kosten[0, 0]) < 4.5 * se + 0.01 * kosten[0, 0]
    # M/M/1: gleiche Dauern in allen Arten -> 1 / (mu - lambda)
    mm1, _ = F.pk_wert([1.0], np.array([[0.2, 0.3, 0.5]]), [[0.7, 0.7, 0.7]], [0.0])
    assert mm1[0, 0] == pytest.approx(1.0 / (1.0 / 0.7 - 1.0), rel=1e-12) == pytest.approx(F.DURCHLAUFZEIT_WAHR)


def test_familie_zelle_gegen_schleife_je_datensatz():
    inst = F.instanzen(4, 5)
    lam, theta = F.datensaetze(4, 100, 150)
    zelle = F.zelle(inst, lam, theta, 0.5, 0.05, "gestreut")
    g = 0.05 * 7 / 3
    for i in range(5):
        a = 0.5 / 3 + 0.5 * inst.w[i]
        c = [0.0, g] + [g * (1 + 2 * e) for e in inst.e[i]]
        richtig = 0
        for d in range(150):
            werte = []
            for v in range(10):
                es = sum(a[v][j] * theta[d][j] for j in range(3))
                es2 = sum(a[v][j] * 2 * theta[d][j] ** 2 for j in range(3))
                rho = lam[d] * es
                werte.append((es + lam[d] * es2 / (2 * (1 - rho)) + c[v] if rho < 1 else math.inf, rho))
            if all(math.isinf(w) for w, _ in werte):
                kleinste = min(r for _, r in werte)
                wahl = min((v for v in range(10) if werte[v][1] <= kleinste * (1 + 1e-12)), key=lambda v: c[v])
            else:
                wahl = min(range(10), key=lambda v: werte[v][0])
            richtig += wahl == 0
        assert zelle.pcs[i] == pytest.approx(richtig / 150, abs=1e-12)


def test_trefferquote_im_linearen_zwei_varianten_fall_gegen_die_formel():
    """Schätzfehler e ~ N(0, σ²/m) verschiebt die Differenz B − A (wahr g) um Δb·e; N Läufe je Variante mit Streuung σ_s."""
    g, db, sigma, m, sigma_s = 1.0, 2.0, 1.0, 4, 10.0
    wdh = 40_000
    e = np.random.default_rng(8).normal(0.0, sigma / math.sqrt(m), wdh)
    modell = np.stack([np.zeros(wdh), g + db * e], axis=1)                       # Kosten von A und B im geschätzten Modell
    grenz = np.mean(AW.grenzwahl(modell) == 0)
    assert grenz == pytest.approx(0.5 * (1 + math.erf(g / math.sqrt(db ** 2 * sigma ** 2 / m) / math.sqrt(2))), abs=0.008)
    quelle = Q.NormalQuelle(V.ertrag(modell), sigma_s, seed=3)
    for n in (50, 200):
        wahl = AW.gleich_verteilt(quelle, wdh, 2, [n], tie_seed=1)[n][0]
        soll = 0.5 * (1 + math.erf(g / math.sqrt(db ** 2 * sigma ** 2 / m + 2 * sigma_s ** 2 / n) / math.sqrt(2)))
        assert np.mean(wahl == 0) == pytest.approx(soll, abs=0.01)


def test_gleich_verteilt_und_sicher_gegen_naive_schleife():
    quelle = Q.NormalQuelle([0.0, 0.3, -0.2, 0.1], [1.0, 2.0, 0.5, 1.0], seed=12)
    aus = AW.gleich_verteilt(quelle, 30, 4, [7, 40])
    z = stats.norm.ppf(1 - 0.05 / 3)
    assert AW.z_bonferroni(4) == pytest.approx(z, abs=1e-9)
    for n in (7, 40):
        wahl, mittel, var = aus[n]
        sich = AW.sicher(mittel, var, n, wahl, z)
        for w in range(30):
            x = [np.array([float(Q.werte(quelle, w, v, j)) for j in range(n)]) for v in range(4)]
            m = [xx.mean() for xx in x]
            s2 = [xx.var(ddof=1) for xx in x]
            b = max(range(4), key=lambda v: m[v])
            assert wahl[w] == b and mittel[w] == pytest.approx(m) and var[w] == pytest.approx(s2)
            assert sich[w] == all(m[b] - m[v] > z * math.sqrt((s2[b] + s2[v]) / n) for v in range(4) if v != b)


def test_schaetzer_folgt_der_inversen_gammaverteilung():
    m = 20
    schaetz = D.datensaetze(21, m, 4000)[:, 2] / 8.0                       # Schätzer / wahre Rate
    assert schaetz.mean() == pytest.approx(m / (m - 1), abs=4 * m / ((m - 1) * math.sqrt(m - 2)) / math.sqrt(4000))
    assert schaetz.std(ddof=1) == pytest.approx(m / ((m - 1) * math.sqrt(m - 2)), rel=0.06)
    assert stats.kstest(m / schaetz, "gamma", args=(m,)).pvalue > 0.001


def test_posterior_ziehungen_gegen_numerisch_normierten_posterior():
    m, schaetzer = 12, np.array([18.0, 12.0, 8.0, 6.0])
    z = RG.posterior_ziehungen(schaetzer, m, seed=3, datensatz=5, anzahl=40_000)
    for j in (0, 3):
        summe = m / schaetzer[j]                                           # beobachtete Summe der m Zeiten
        gitter = np.linspace(1e-3, 5 * schaetzer[j], 200_001)
        log_d = m * np.log(gitter) - gitter * summe - np.log(gitter)       # Likelihood × Jeffreys-Prior 1/Rate
        dichte = np.exp(log_d - log_d.max())
        dichte /= dichte.sum()
        mittel = float((dichte * gitter).sum())
        sd = math.sqrt(float((dichte * (gitter - mittel) ** 2).sum()))
        assert z[:, j].mean() == pytest.approx(mittel, abs=4 * sd / math.sqrt(40_000))
        assert z[:, j].std() == pytest.approx(sd, rel=0.03)
    assert stats.kstest(z[:, 1] * m / 12.0, "gamma", args=(m,)).pvalue > 0.001


def test_posterior_regeln_gegen_schleifen():
    rng = np.random.default_rng(4)
    for _ in range(50):
        f = rng.gamma(3.0, 1.0, (101, 6))
        zaehl = [sum(1 for zeile in f if min(range(6), key=lambda v: zeile[v]) == v) for v in range(6)]
        assert RG.regel_haeufigste_beste(f) == max(range(6), key=lambda v: zaehl[v])
        assert RG.regel_median(f) == min(range(6), key=lambda v: sorted(f[:, v])[50])
        assert RG.regel_quantil(f, 0.95) == min(range(6), key=lambda v: sorted(f[:, v])[95])


def test_zielwert_der_zuteilregel_gegen_schleife():
    rng = np.random.default_rng(9)
    for _ in range(20):
        kosten = rng.uniform(80, 90, (3, 5))
        g = rng.normal(0, 30, (3, 5, 4))
        anzahlen = rng.integers(10, 200, (6, 4))
        ziel = RG.fehlentscheidungs_summe(kosten, g, anzahlen, 2.0)
        for d in range(3):
            b = int(np.argmin(kosten[d]))
            for a in range(6):
                soll = 0.0
                for s in range(5):
                    abstand = kosten[d, s] - kosten[d, b]
                    if s == b or abstand <= 2.0:
                        continue
                    var = sum((g[d, s, j] - g[d, b, j]) ** 2 / anzahlen[a, j] for j in range(4))
                    soll += stats.norm.cdf(-abstand / math.sqrt(var))
                assert ziel[d, a] == pytest.approx(soll, abs=1e-9)


def test_richtig_gegen_wahrheit_und_im_modell_werden_nicht_verwechselt():
    """Eine konstruierte Lage, in der beide Urteile auseinanderfallen: die Grenzwahl ist im Modell immer gut, gegen die Wahrheit nicht."""
    wahr = KE.kosten_matrix(V.verteilungen(15), D.WAHR[None, :])[0]
    rampe = D.WAHR.copy()
    rampe[3] = 5.5
    modell = KE.kosten_matrix(V.verteilungen(15), rampe[None, :])[0]
    wahl = int(AW.grenzwahl(modell))
    assert V.verteilungen(15)[wahl] == (2, 3, 5)
    assert AW.gut_im_modell(modell, wahl, 2) and not AW.gut_gegen_wahrheit(wahr, wahl, 2)
    wahr_beste = int(np.argmin(wahr))
    assert AW.gut_gegen_wahrheit(wahr, wahr_beste, 2) and not AW.gut_im_modell(modell, wahr_beste, 0.5)
