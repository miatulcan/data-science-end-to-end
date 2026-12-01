"""Configura las importaciones del proyecto para pytest."""

import sys
from pathlib import Path

RUTA_PROYECTO = Path(__file__).resolve().parent
if str(RUTA_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RUTA_PROYECTO))
