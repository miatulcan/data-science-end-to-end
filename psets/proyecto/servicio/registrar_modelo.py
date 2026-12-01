"""Registra una versión nueva del artefacto final disponible para Walmart."""

import os
from pathlib import Path

import mlflow
import mlflow.sklearn

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[3]
RUTA_TRACKING = (RAIZ_REPOSITORIO / ".mlflow" / "tracking").as_uri()
ID_CORRIDA_ORIGEN = os.environ.get(
    "MLFLOW_RUN_ID", "c01da7c8436b4202947cad369a7c3c64"
)
NOMBRE_MODELO = "pronostico-walmart"
MAE_PRUEBA = float(os.environ.get("MAE_PRUEBA", "1.3956"))


# Carga el pipeline existente y lo registra como una versión inmutable nueva.
def registrar_modelo() -> str:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", RUTA_TRACKING))
    modelo = mlflow.sklearn.load_model(
        f"runs:/{ID_CORRIDA_ORIGEN}/modelo"
    )
    mlflow.set_experiment("pronostico-walmart-versionado")
    with mlflow.start_run(run_name="linea-base-mediana"):
        mlflow.log_param("corrida_origen", ID_CORRIDA_ORIGEN)
        mlflow.log_metric("mae_prueba", MAE_PRUEBA)
        informacion_modelo = mlflow.sklearn.log_model(
            modelo,
            artifact_path="modelo",
            registered_model_name=NOMBRE_MODELO,
        )

    version = informacion_modelo.registered_model_version
    if version is None:
        raise RuntimeError("MLflow no devolvió el número de la versión registrada.")
    print(
        f"Versión {version} de {NOMBRE_MODELO}: "
        f"MAE de prueba {MAE_PRUEBA:.4f}"
    )
    return str(version)


if __name__ == "__main__":
    registrar_modelo()
