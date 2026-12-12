"""Registra una versión nueva de un candidato evaluado con corte temporal."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
import mlflow
import mlflow.sklearn
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from modelado.evaluar_modelos import COLUMNAS, cargar, dividir
from modelado.pipeline_proyecto import construir_preparacion


RAIZ = Path(__file__).resolve().parents[3]
TRACKING = (RAIZ / ".mlflow" / "tracking").as_uri()
NOMBRE_MODELO = "pronostico-walmart"


def registrar_modelo(nombre: str) -> str:
    estimadores = {"mediana": DummyRegressor(strategy="median"), "ridge_10": Ridge(alpha=10.0)}
    if nombre not in estimadores:
        raise ValueError(f"Candidato no evaluado: {nombre}")
    entrenamiento, validacion, prueba = dividir(cargar())
    modelo = Pipeline([("preparar", construir_preparacion()), ("modelo", estimadores[nombre])])
    modelo.fit(entrenamiento[COLUMNAS], entrenamiento.UNITS)
    resultado = {
        "mae_validacion": round(float(mean_absolute_error(validacion.UNITS, modelo.predict(validacion[COLUMNAS]))), 4),
        "mae_prueba": round(float(mean_absolute_error(prueba.UNITS, modelo.predict(prueba[COLUMNAS]))), 4),
    }
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", TRACKING))
    mlflow.set_experiment("pronostico-walmart-temporal")
    with mlflow.start_run(run_name=nombre):
        mlflow.log_params({"candidato": nombre, "unidad": "fecha-tienda-categoria", "corte": "70/15/15 temporal"})
        mlflow.log_metrics({"mae_validacion": resultado["mae_validacion"], "mae_prueba": resultado["mae_prueba"]})
        opciones = {"registered_model_name": NOMBRE_MODELO}
        if int(mlflow.__version__.split(".")[0]) >= 3:
            opciones.update(name="modelo", skops_trusted_types=["numpy.dtype"])
        else:
            opciones["artifact_path"] = "modelo"
        info = mlflow.sklearn.log_model(modelo, **opciones)
    if info.registered_model_version is None:
        raise RuntimeError("MLflow no devolvió versión")
    version = str(info.registered_model_version)
    print(f"{NOMBRE_MODELO} versión {version}: {nombre}, MAE validación {resultado['mae_validacion']}, prueba {resultado['mae_prueba']}")
    return version


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("nombre", choices=["mediana", "ridge_10"])
    registrar_modelo(parser.parse_args().nombre)
