"""Pfade für die Tests: Wurzelordner (App-Module) und tools/ (nur Erzeuger: Ersatzmodell und Gegenmittel)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
