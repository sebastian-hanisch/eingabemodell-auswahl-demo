"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben.

Die Hervorhebung ist zustandslos (`aktives_preset` vergleicht jeden Regler aus SETTING_SPECS mit dem Preset; der Zufalls-Seed gehört dazu). Geprüft
wird jeder Regler, auch die Regler bei den Experimenten."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import ema_constants as C
import ema_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} wird nicht gezeichnet")


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert "Bis wohin helfen mehr Läufe?" in at.title[0].value


def test_beim_start_ist_genau_das_standard_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [C.STANDARD_PRESET]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es_im_naechsten_lauf(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]


def test_jeder_regler_steht_in_setting_specs():
    at = _app()
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at, art) if w.key}
    assert schluessel == set(P.SETTING_SPECS), schluessel ^ set(P.SETTING_SPECS)


def _anderer_wert(state_key, aktuell):
    spec = P.SETTING_SPECS[state_key]
    if spec.options:
        return next(o for o in spec.options if o != aktuell)
    return spec.hi if aktuell != spec.hi else spec.lo


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    regler = _regler(at, state_key)
    neu = _anderer_wert(state_key, P.SETTING_SPECS[state_key].default)
    regler.set_value(neu).run()
    assert not at.exception, [str(e) for e in at.exception]
    # Standard ist nicht mehr hervorgehoben; hervorgehoben ist höchstens ein Preset, dessen Werte genau diesen Stand ergeben (δ = 5, h = 0)
    stand = {k: s.default for k, s in P.SETTING_SPECS.items()} | {state_key: neu}
    passend = [n for n in C.PRESETS if P.preset_werte(n) == stand]
    assert C.STANDARD_PRESET not in passend
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == passend
    if state_key != "seed_input":                       # ein Preset lässt den Zufalls-Seed auf dem Standardwert zurück
        at.sidebar.button(key=f"preset_{C.STANDARD_PRESET}").click().run()
        assert _typen(at)[C.STANDARD_PRESET] == "primary"
