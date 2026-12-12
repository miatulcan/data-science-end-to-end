"""Asigna el alias de producción a una versión del modelo Walmart."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
import mlflow
from mlflow import MlflowClient

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[3]
RUTA_TRACKING = (RAIZ_REPOSITORIO / ".mlflow" / "tracking").as_uri()
NOMBRE_MODELO = "pronostico-walmart"
ALIAS_PRODUCCION = "produccion"


# Valida la versión indicada y mueve a ella el alias de producción.
def promover_modelo(version: str) -> None:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", RUTA_TRACKING))
    cliente = MlflowClient()
    cliente.set_registered_model_alias(
        NOMBRE_MODELO, ALIAS_PRODUCCION, version
    )
    cliente.set_model_version_tag(
        NOMBRE_MODELO, version, "decision_produccion", "aprobada"
    )
    print(
        f"{NOMBRE_MODELO}@{ALIAS_PRODUCCION} apunta ahora a la versión {version}"
    )


if __name__ == "__main__":
    analizador = argparse.ArgumentParser()
    analizador.add_argument("version", help="Número de la versión que se promoverá")
    argumentos = analizador.parse_args()
    promover_modelo(argumentos.version)
