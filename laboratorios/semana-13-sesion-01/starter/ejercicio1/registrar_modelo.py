"""Entrena el modelo de la tarifa, mide su error y lo registra en el
registro de modelos de MLflow como una version nueva de "tarifa-taxis".

    python registrar_modelo.py 64

El numero es el tamano de la capa oculta de la red neuronal. Cada vez que
lo corres, el registro guarda una version nueva, con su numero, su corrida
y su metrica: ninguna version reemplaza a otra.
"""

import logging
import os
import sys

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

from preparacion_taxis import dividir, preparacion

logging.getLogger("mlflow").setLevel(logging.ERROR)

NOMBRE = "tarifa-taxis"

neuronas = int(sys.argv[1])
viajes = pd.read_csv("viajes_features.csv")
caracteristicas_entrenamiento, caracteristicas_prueba, tarifas_entrenamiento, tarifas_prueba = dividir(viajes)

mlflow.set_experiment("tarifa-taxis-registro")
with mlflow.start_run(run_name=f"red-{neuronas}"):
    modelo = Pipeline([
        ("preparar", preparacion()),
        ("modelo", MLPRegressor(hidden_layer_sizes=(neuronas,), max_iter=1000, random_state=42)),
    ])
    modelo.fit(caracteristicas_entrenamiento, tarifas_entrenamiento)
    mae = mean_absolute_error(
        tarifas_prueba, modelo.predict(caracteristicas_prueba)
    )
    mlflow.log_param("neuronas", neuronas)
    mlflow.log_metric("mae", mae)

    opciones = {"registered_model_name": NOMBRE}
    if int(mlflow.__version__.split(".")[0]) >= 3:
        opciones.update(name="modelo", skops_trusted_types=[
            "numpy.dtype", "sklearn.neural_network._stochastic_optimizers.AdamOptimizer"
        ])
    else:
        opciones["artifact_path"] = "modelo"
    informacion_modelo = mlflow.sklearn.log_model(modelo, **opciones)
    version = informacion_modelo.registered_model_version

print(f"Version {version} de {NOMBRE}: red de {neuronas} neuronas, MAE {mae:.4f}")
