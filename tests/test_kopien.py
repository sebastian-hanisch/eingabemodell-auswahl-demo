"""Kopierte Dateien stimmen mit ihrer Quelle überein, wenn die Quelle neben dem Repo liegt (sonst übersprungen).

* ema_rng, ema_konstanten, ema_quellen, ema_rinott, ema_kn, ema_vehikel, ema_format: Kopien aus auswahlzusage-demo, nur das Präfix ersetzt,
  davor eine Herkunftszeile.
* modul_frisch.py und seine Tests: wörtliche Kopie aus taktik-muster-demo."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
AUSWAHL = ROOT.parent / "auswahlzusage-demo"
VORLAGE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
TAKTIK = ROOT.parent / "taktik-muster-demo"
MODULE = ("rng", "konstanten", "quellen", "rinott", "kn", "vehikel", "format")


def _text(pfad: Path) -> str:
    return pfad.read_bytes().decode("utf-8").replace("\r\n", "\n")


@pytest.mark.skipif(not (AUSWAHL / "asz_rng.py").is_file(), reason="auswahlzusage-demo liegt nicht neben dem Repo")
@pytest.mark.parametrize("name", MODULE)
def test_modul_ist_eine_kopie_mit_ersetztem_praefix(name):
    kopf, rest = _text(ROOT / f"ema_{name}.py").split("\n", 1)
    assert kopf.startswith(f"# Herkunft: Kopie von auswahlzusage-demo/asz_{name}.py")
    assert rest == _text(AUSWAHL / f"asz_{name}.py").replace("asz_", "ema_")


@pytest.mark.skipif(not VORLAGE.is_file(), reason="Vorlage liegt nicht neben dem Repo")
def test_splitmix64_teil_ist_woertlich_die_vorlage():
    marke = "MASK = (1 << 64) - 1"
    vorlage = _text(VORLAGE)
    vorlage = vorlage[vorlage.index(marke):].strip()
    kopie = _text(ROOT / "ema_rng.py")
    kopie = kopie[kopie.index(marke):]
    kopie = kopie[: kopie.index("# --- vektorisierte Fassung")].strip()
    assert kopie == vorlage


@pytest.mark.skipif(not (TAKTIK / "modul_frisch.py").is_file(), reason="taktik-muster-demo liegt nicht neben dem Repo")
def test_modul_frisch_ist_eine_kopie():
    assert (ROOT / "modul_frisch.py").read_bytes().replace(b"\r\n", b"\n") == (TAKTIK / "modul_frisch.py").read_bytes().replace(b"\r\n", b"\n")
    quelle = _text(TAKTIK / "tests" / "test_modul_frisch.py").strip()
    kopie = _text(ROOT / "tests" / "test_modul_frisch.py")
    assert kopie.startswith(quelle)          # dahinter steht nur der zusätzliche Aufbau-Test für app.py
