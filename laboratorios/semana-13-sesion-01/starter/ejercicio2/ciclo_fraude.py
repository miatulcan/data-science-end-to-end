"""Ejercicio 2: el ciclo de vida del modelo de fraude.

El equipo entrena modelos candidatos de fraude cada tanto. Cada candidato
se registra como una version de "fraude-pagos", con su recall y su
precision al umbral de 0.10. Una version llega a "produccion" solo si
detecta mas fraudes (mayor recall) que la que esta ahi ahora. Cada
version queda etiquetada con el resultado de esa comparacion.

    python ciclo_fraude.py

Despues de resolver, corre python comprobar.py hasta que los cinco pasos
digan OK.
"""

import logging
import os

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preparacion_pagos import agregar_features, columnas, preparacion

logging.getLogger("mlflow").setLevel(logging.ERROR)

NOMBRE = "fraude-pagos"
ALIAS = "produccion"
UMBRAL = 0.10


# Prepara las features y separa los pagos en entrenamiento y prueba.
def datos():
    """Prepara las features y separa los pagos en entrenamiento y prueba."""
    pagos = agregar_features(pd.read_csv("pagos_taxi.csv"))
    return train_test_split(
        columnas(pagos),
        pagos["es_fraude"],
        test_size=0.2,
        random_state=42,
        stratify=pagos["es_fraude"],
    )


# Calcula recall y precision para el umbral operativo de fraude.
def evaluar(modelo, X_prueba, y_prueba):
    """Calcula recall y precision para el umbral operativo de fraude."""
    pagos_en_revision = modelo.predict_proba(X_prueba)[:, 1] >= UMBRAL
    return {
        "recall": recall_score(y_prueba, pagos_en_revision),
        "precision": precision_score(y_prueba, pagos_en_revision),
    }


# Registra el candidato, sus metricas y devuelve el numero de version creado.
def registrar(modelo, nombre_corrida, metricas):
    """Guarda el modelo y sus metricas en una corrida nueva, lo registra
    como version nueva de NOMBRE, y devuelve el numero de version."""
    with mlflow.start_run(run_name=nombre_corrida):
        mlflow.log_metrics(metricas)
        opciones = {"registered_model_name": NOMBRE}
        if int(mlflow.__version__.split(".")[0]) >= 3:
            tipos_confiables = ["numpy.dtype"]
            if isinstance(modelo, Pipeline) and isinstance(
                modelo.named_steps["modelo"], GradientBoostingClassifier
            ):
                tipos_confiables.append("sklearn.tree._tree.Tree")
            opciones.update(name="modelo", skops_trusted_types=tipos_confiables)
        else:
            opciones["artifact_path"] = "modelo"
        informacion_modelo = mlflow.sklearn.log_model(modelo, **opciones)
    return int(informacion_modelo.registered_model_version)


# Recupera de la corrida de origen una métrica de la versión registrada.
def metrica_de(version, metrica):
    """La metrica guardada en la corrida que produjo esa version."""
    cliente = MlflowClient()
    version_registrada = cliente.get_model_version(NOMBRE, str(version))
    corrida = cliente.get_run(version_registrada.run_id)
    return corrida.data.metrics.get(metrica)


# Devuelve la versión que tiene el alias de producción o None si no existe.
def version_en_produccion():
    """El numero de la version con el alias ALIAS, o None si ninguna lo tiene."""
    try:
        version_registrada = MlflowClient().get_model_version_by_alias(NOMBRE, ALIAS)
    except MlflowException:
        return None
    return int(version_registrada.version)


# Promueve solo si aumenta el recall y etiqueta la comparación de la versión.
def promover_si_mejora(version):
    """Pone ALIAS en la version si no hay ninguna en produccion, o si su
    recall es mayor que el de la de produccion. Devuelve True si la promovio.
    En cualquier caso, etiqueta la version."""
    cliente = MlflowClient()
    actual = version_en_produccion()
    recall_nuevo = metrica_de(version, "recall")
    recall_actual = metrica_de(actual, "recall") if actual is not None else None
    mejora = actual is None or recall_nuevo > recall_actual

    if mejora:
        cliente.set_registered_model_alias(NOMBRE, ALIAS, str(version))

    comparada_con = str(actual) if actual is not None else "ninguna"
    cliente.set_model_version_tag(
        NOMBRE, str(version), "validacion", "aprobada" if mejora else "rechazada"
    )
    cliente.set_model_version_tag(NOMBRE, str(version), "comparada_con", comparada_con)
    return mejora


if __name__ == "__main__":
    mlflow.set_experiment("fraude-pagos-ciclo")
    X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = datos()
    candidatos = [
        ("logistica", LogisticRegression(max_iter=1000)),
        ("gradient-boosting", GradientBoostingClassifier(random_state=42)),
        ("logistica-muy-regularizada", LogisticRegression(C=0.001, max_iter=1000)),
    ]
    for nombre, estimador in candidatos:
        modelo = Pipeline([("preparar", preparacion()), ("modelo", estimador)])
        modelo.fit(X_entrenamiento, y_entrenamiento)
        metricas = evaluar(modelo, X_prueba, y_prueba)
        version = registrar(modelo, nombre, metricas)
        promovida = promover_si_mejora(version)
        print(f"{nombre}: version {version}, recall {metricas['recall']:.3f}, precision {metricas['precision']:.3f}, promovida: {promovida}")
    print(f"En produccion: version {version_en_produccion()}")
