"""Pruebas del contrato HTTP del servicio de pronóstico Walmart."""

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

import servicio.api as api
from modelado.pipeline_proyecto import (
    COLUMNAS_MODELO,
    construir_preparacion,
    crear_features_prediccion,
)

PETICION = {"DATE": "2016-04-04", "STORE_ID": "CA_1", "CAT_ID": "FOODS"}


# Crea un pipeline determinista que devuelve veinte unidades por petición.
def crear_modelo_prueba() -> Pipeline:
    datos = crear_features_prediccion(
        pd.Timestamp(PETICION["DATE"]).date(),
        PETICION["STORE_ID"],
        PETICION["CAT_ID"],
    )
    modelo_prueba = Pipeline(
        [
            ("preparar", construir_preparacion()),
            ("modelo", DummyRegressor(strategy="mean")),
        ]
    )
    modelo_prueba.fit(
        pd.concat([datos, datos], ignore_index=True)[COLUMNAS_MODELO],
        [20.0, 20.0],
    )
    return modelo_prueba


api.modelo = crear_modelo_prueba()
cliente = TestClient(api.app)


# Comprueba que la ruta de salud confirma la disponibilidad del modelo de prueba.
def test_salud():
    respuesta = cliente.get("/salud")
    assert respuesta.status_code == 200
    assert respuesta.json() == {"estado": "ok", "modelo_cargado": True}


# Verifica las features derivadas con una fecha y una combinación conocidas.
def test_features_reproducen_calendario_y_d_num():
    datos = crear_features_prediccion(
        pd.Timestamp("2012-09-27").date(), "WI_2", "FOODS"
    )
    assert datos.loc[0, "YEAR"] == 2012
    assert datos.loc[0, "D_NUM"] == 608
    assert datos.loc[0, "tienda_categoria"] == "WI_2__FOODS"
    assert datos.loc[0, "es_fin_de_semana"] == 0
    assert np.isclose(datos.loc[0, "dia_sin"], np.sin(2 * np.pi * 3 / 7))
    assert np.isclose(datos.loc[0, "dia_cos"], np.cos(2 * np.pi * 3 / 7))


# Comprueba que una petición válida recibe la predicción del modelo de prueba.
def test_prediccion_valida():
    respuesta = cliente.post("/predecir", json=PETICION)
    assert respuesta.status_code == 200
    assert respuesta.json() == {"unidades_estimadas": 20.0}


# Comprueba que una petición sin tienda se rechaza antes de llegar al modelo.
def test_peticion_sin_tienda_recibe_422():
    peticion_invalida = PETICION.copy()
    peticion_invalida.pop("STORE_ID")
    respuesta = cliente.post("/predecir", json=peticion_invalida)
    assert respuesta.status_code == 422
