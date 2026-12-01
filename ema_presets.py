"""Permalink (Begrenzen und Einrasten), Presets (Schnellstart in der Seitenleiste) und Zufalls-Seed-Button.

Alle Regler (Seitenleiste und Experimente) stehen in SETTING_SPECS; ein Preset ist genau dann hervorgehoben, wenn jeder Regler seinem Wert
bzw. dem Standardwert entspricht."""

import random
from dataclasses import dataclass

import streamlit as st

import ema_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple = ()


def _wahl(url, caster, default, options):
    return SettingSpec(url, caster, default, options=tuple(options))


SETTING_SPECS = {
    "m_wahl": _wahl("m", int, C.DEFAULT_M, C.M_WERTE),
    "delta_wahl": _wahl("delta", int, C.DEFAULT_DELTA, C.DELTA_WERTE),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "e1_verfahren": _wahl("verf", str, C.DEFAULT_E1_VERFAHREN, C.VERFAHREN_WAHL),
    "e2_m": _wahl("f_m", int, C.DEFAULT_E2_M, C.E2_M_WERTE),
    "e2_verfahren": _wahl("f_verf", str, C.DEFAULT_E2_VERFAHREN, C.E2_VERFAHREN),
    "e3_quelle": _wahl("q", int, C.DEFAULT_E3_QUELLE, C.E3_QUELLEN),
    "e3_shift": SettingSpec("q_p", int, C.DEFAULT_E3_SHIFT, C.E3_SHIFT_MIN, C.E3_SHIFT_MAX),
    "e4_regel": _wahl("regel", str, C.DEFAULT_E4_REGEL, C.E4_REGELN),
    "e5_h": _wahl("h", float, C.DEFAULT_E5_H, C.E5_H_WERTE),
    "e5_abstand": _wahl("g", float, C.DEFAULT_E5_ABSTAND, C.E5_ABSTAENDE),
    "e5_m": _wahl("g_m", int, C.DEFAULT_E5_M, C.M_WERTE),
    "e5_lage": _wahl("lage", str, C.DEFAULT_E5_LAGE, C.E5_LAGEN),
    "e5_instanz": SettingSpec("inst", int, C.DEFAULT_E5_INSTANZ, C.E5_INSTANZ_MIN, C.E5_INSTANZ_MAX),
}
PRESET_KEYS = {"m": "m_wahl", "delta": "delta_wahl", "seed": "seed_input", "e1_verfahren": "e1_verfahren", "e5_h": "e5_h"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def wert(state_key):
    return st.session_state.get(state_key, SETTING_SPECS[state_key].default)


def einrasten(spec: SettingSpec, roh):
    """Rohwert (aus der Adresszeile) umwandeln und auf Grenzen bzw. die nächste Option bringen; None, wenn unbrauchbar."""
    try:
        value = spec.caster(roh)
    except (ValueError, TypeError, OverflowError):
        return None
    if isinstance(value, float) and value != value:
        return None
    if spec.options:
        if isinstance(spec.options[0], str):
            return value if value in spec.options else None
        try:
            return min(spec.options, key=lambda o: abs(float(o) - float(value)))
        except OverflowError:
            return None
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf Grenzen und Optionen gebracht."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            value = einrasten(spec, qp[spec.url_param])
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params():
    """Die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, spec in SETTING_SPECS.items():
            st.query_params[spec.url_param] = str(wert(state_key))
    except Exception:
        pass


def preset_werte(name) -> dict:
    """Vollständige Reglerwerte eines Presets: Standardwerte, überschrieben mit den Einträgen des Presets. Der Zufalls-Seed bleibt außen vor."""
    preset = C.PRESETS[name]
    werte = {state_key: spec.default for state_key, spec in SETTING_SPECS.items()}
    for key, value in preset.items():
        werte[PRESET_KEYS[key]] = value
    return werte


def apply_preset(name):
    for state_key, value in preset_werte(name).items():
        st.session_state[state_key] = value


def aktives_preset():
    """Name des Presets, dessen Werte genau den aktuellen Einstellungen entsprechen, sonst None (zustandslos)."""
    for name in C.PRESETS:
        if all(wert(state_key) == v for state_key, v in preset_werte(name).items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
                  type="primary" if aktiv == name else "secondary")


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
