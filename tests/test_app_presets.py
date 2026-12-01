"""Die ganze App je Preset und an den Rändern der Regler: keine Ausnahme, keine Fehlermeldung, die Verdikt-Zeilen passen zu den Zahlen."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import ema_constants as C
import ema_ergebnisse as E
from ema_format import anteil

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app(**werte) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, v in werte.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _verdikte(at) -> list:
    return [(art, e.value) for art in ("success", "info", "warning", "error") for e in getattr(at, art)]


def _mit(at, teil) -> list:
    return [(a, t) for a, t in _verdikte(at) if teil in t]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_laeuft_und_zeigt_keine_fehlermeldung(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert not [t for a, t in _verdikte(at) if a == "error"]


def test_standard_zeigt_die_grenze_und_den_ersten_zweig_der_falle():
    at = _app()
    m500 = anteil(E.grenz_quote(500, 2).wert)
    assert _mit(at, "Mit 500 Beobachtungen je Quelle") and m500 in _mit(at, "Mit 500 Beobachtungen je Quelle")[0][1]
    art, text = _mit(at, "Im geschätzten Modell liegt die Wahl")[0]
    assert art == "warning"
    assert _mit(at, "Gemessen mit gleich verteilt, 1 000 Läufe je Verteilung")


def test_wenig_daten_meldet_nicht_gemessene_laeufe():
    at = _app(m_wahl=50, e1_verfahren="g100")
    assert ("info", "Mit endlich vielen Läufen hier nicht gemessen.") in _verdikte(at)
    assert [i.value for i in at.info if "Für m = 50 sind die Aufteilungen nicht gemessen" in i.value]


def test_viele_daten_und_weites_ziel_melden_kaum_stoerung():
    for werte in ({"m_wahl": 2000}, {"delta_wahl": 5}):
        at = _app(**werte)
        assert _mit(at, "Bei diesem Ziel stört das Eingabemodell kaum")


def test_nullprobe_meldet_die_nullprobe():
    at = _app(e5_h=0.0)
    art, text = _mit(at, "Nullprobe (per Bauart)")[0]
    assert art == "success"


def test_zelle_ohne_messung_in_experiment_2():
    at = _app(e2_m=100, e2_verfahren="g1000")
    assert ("info", "Diese Zelle ist nicht gemessen.") in _verdikte(at)


@pytest.mark.parametrize("werte", [
    {"m_wahl": 50, "delta_wahl": 5, "e1_verfahren": "kn2", "e2_m": 100, "e2_verfahren": "kn2", "e3_quelle": 0, "e3_shift": -25, "e4_regel": "quantil95",
     "e5_h": 1.0, "e5_abstand": 0.2, "e5_m": 50, "e5_lage": "gestreut", "e5_instanz": 400},
    {"m_wahl": 2000, "delta_wahl": 2, "e1_verfahren": "g10", "e2_m": 500, "e2_verfahren": "g10", "e3_quelle": 3, "e3_shift": 25, "e4_regel": "haeufigste_beste",
     "e5_h": 0.1, "e5_abstand": 0.02, "e5_m": 2000, "e5_lage": "ungünstig", "e5_instanz": 1},
    {"m_wahl": 100, "e1_verfahren": "kn5", "e2_verfahren": "g100", "e3_shift": 0, "seed_input": 999_999},
])
def test_reglerraender_ohne_ausnahme(werte):
    at = _app(**werte)
    assert not [t for a, t in _verdikte(at) if a == "error"]


@pytest.mark.parametrize("m", C.M_WERTE)
def test_jedes_m_laeuft(m):
    at = _app(m_wahl=m, e1_verfahren="g10")
    assert _mit(at, "Beobachtungen je Quelle: Mit unendlich vielen Läufen")
