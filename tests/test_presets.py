"""Presets und Permalink: Vollständigkeit, gültige Werte, Einrasten."""

import pytest

import ema_constants as C
import ema_presets as P


def test_jedes_preset_hat_eine_hilfe_und_nur_bekannte_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]
    assert list(C.PRESETS) == ["Wenig Daten (m = 50)", "Standard (m = 500)", "Viele Daten (m = 2 000)", "Weites Ziel (PGS(5))", "Nullprobe (Auftragsmix)"]


def test_preset_werte_sind_gueltig():
    for name in C.PRESETS:
        for key, value in P.preset_werte(name).items():
            spec = P.SETTING_SPECS[key]
            if spec.options:
                assert value in spec.options, (name, key, value)
            else:
                assert spec.lo <= value <= spec.hi, (name, key, value)


def test_presets_sind_paarweise_verschieden_und_standard_ist_die_voreinstellung():
    alle = [tuple(sorted(P.preset_werte(n).items())) for n in C.PRESETS]
    assert len(set(alle)) == len(alle)
    assert P.preset_werte(C.STANDARD_PRESET) == {k: s.default for k, s in P.SETTING_SPECS.items()}


def test_die_presets_stellen_was_ihr_name_sagt():
    assert P.preset_werte("Wenig Daten (m = 50)")["m_wahl"] == 50
    assert P.preset_werte("Viele Daten (m = 2 000)")["m_wahl"] == 2000
    assert P.preset_werte("Weites Ziel (PGS(5))")["delta_wahl"] == 5
    assert P.preset_werte("Nullprobe (Auftragsmix)")["e5_h"] == 0.0
    assert P.preset_werte(C.STANDARD_PRESET)["m_wahl"] == 500 and P.preset_werte(C.STANDARD_PRESET)["delta_wahl"] == 2


@pytest.mark.parametrize("key,roh,soll", [
    ("m_wahl", "130", 100), ("m_wahl", "99999", 2000), ("delta_wahl", "4", 5), ("seed_input", "-3", 0), ("seed_input", "1e9", None),
    ("e3_shift", "80", 25), ("e3_shift", "-80", -25), ("e5_h", "0.3", 0.25), ("e5_h", "nan", None), ("e5_abstand", "0.07", 0.05),
    ("e1_verfahren", "kn2", "kn2"), ("e1_verfahren", "xyz", None), ("e5_lage", "gestreut", "gestreut"), ("e5_instanz", "1000", 400),
    ("e4_regel", "median", "median"), ("e2_m", "130", 100), ("e3_quelle", "7", 3),
])
def test_einrasten(key, roh, soll):
    assert P.einrasten(P.SETTING_SPECS[key], roh) == soll


def test_url_namen_sind_eindeutig():
    namen = [s.url_param for s in P.SETTING_SPECS.values()]
    assert len(set(namen)) == len(namen)
