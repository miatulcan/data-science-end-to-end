"""Exporta desde MLflow a joblib el pipeline final del proyecto Walmart."""

import os
from pathlib import Path

import joblib
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[3]
RUTA_TRACKING_POR_DEFECTO = (RAIZ_REPOSITORIO / ".mlflow" / "tracking").as_uri()
RUTA_MODELO = Path(__file__).resolve().parent / "modelo.joblib"
RUTA_VERSION = Path(__file__).resolve().parent / "modelo_version.txt"
NOMBRE_MODELO = "pronostico-walmart"
ALIAS_PRODUCCION = "produccion"


# Carga el artefacto MLflow configurado y lo guarda junto a la API.
def exportar_modelo() -> Path:
    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", RUTA_TRACKING_POR_DEFECTO)
    )
    version_registrada = MlflowClient().get_model_version_by_alias(
        NOMBRE_MODELO, ALIAS_PRODUCCION
    )
    modelo = mlflow.sklearn.load_model(
        f"models:/{NOMBRE_MODELO}@{ALIAS_PRODUCCION}"
    )
    joblib.dump(modelo, RUTA_MODELO)
    RUTA_VERSION.write_text(f"{version_registrada.version}\n", encoding="utf-8")
    print(
        f"Versión {version_registrada.version} exportada a "
        f"{RUTA_MODELO} y {RUTA_VERSION}"
    )
    return RUTA_MODELO


if __name__ == "__main__":
    exportar_modelo()
