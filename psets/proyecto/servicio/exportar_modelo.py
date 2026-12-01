"""Exporta desde MLflow a joblib el pipeline final del proyecto Walmart."""

import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[3]
RUTA_TRACKING_POR_DEFECTO = (RAIZ_REPOSITORIO / ".mlflow" / "tracking").as_uri()
ID_CORRIDA_MODELO = os.environ.get(
    "MLFLOW_RUN_ID", "c01da7c8436b4202947cad369a7c3c64"
)
RUTA_MODELO = Path(__file__).resolve().parent / "modelo.joblib"


# Carga el artefacto MLflow configurado y lo guarda junto a la API.
def exportar_modelo() -> Path:
    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", RUTA_TRACKING_POR_DEFECTO)
    )
    modelo = mlflow.sklearn.load_model(f"runs:/{ID_CORRIDA_MODELO}/modelo")
    joblib.dump(modelo, RUTA_MODELO)
    print(f"Modelo exportado a {RUTA_MODELO} desde la corrida {ID_CORRIDA_MODELO}")
    return RUTA_MODELO


if __name__ == "__main__":
    exportar_modelo()
