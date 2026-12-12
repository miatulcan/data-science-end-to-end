"""Pruebas del contrato HTTP del servicio de pronóstico Walmart."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from monitoreo.deriva import MonitorDeriva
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


# Prepara un cliente aislado con un modelo y un registro temporales.
@pytest.fixture
def cliente(tmp_path):
    api.modelo = crear_modelo_prueba()
    api.version_modelo = "7"
    api.RUTA_REGISTRO = tmp_path / "predicciones.jsonl"
    api.metricas = api.Metricas()
    api.monitor_deriva = None
    return TestClient(api.app, raise_server_exceptions=False)


# Comprueba que la ruta de salud confirma la disponibilidad del modelo de prueba.
def test_salud(cliente):
    respuesta = cliente.get("/salud")
    assert respuesta.status_code == 200
    assert respuesta.json() == {
        "estado": "ok",
        "modelo_cargado": True,
        "version_modelo": "7",
    }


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
def test_prediccion_valida(cliente):
    respuesta = cliente.post("/predecir", json=PETICION)
    assert respuesta.status_code == 200
    assert respuesta.json()["unidades_estimadas"] == 20.0
    assert respuesta.json()["version_modelo"] == "7"
    assert respuesta.json()["id_prediccion"]


# Comprueba que una petición sin tienda se rechaza antes de llegar al modelo.
def test_peticion_sin_tienda_recibe_422(cliente):
    peticion_invalida = PETICION.copy()
    peticion_invalida.pop("STORE_ID")
    respuesta = cliente.post("/predecir", json=peticion_invalida)
    assert respuesta.status_code == 422


# Comprueba que el servicio registra entrada, salida, hora e identidad del modelo.
def test_prediccion_queda_registrada(cliente):
    respuesta = cliente.post("/predecir", json=PETICION)
    linea = api.RUTA_REGISTRO.read_text(encoding="utf-8").strip()
    registro = json.loads(linea)
    assert registro["id_prediccion"] == respuesta.json()["id_prediccion"]
    assert registro["version_modelo"] == "7"
    assert registro["entrada"] == PETICION
    assert registro["salida"] == {"unidades_estimadas": 20.0}
    assert registro["momento"]


# Verifica que los errores de validación y del modelo se cuentan por separado.
def test_metricas_separan_errores_de_validacion_y_servidor(cliente, monkeypatch):
    class ModeloQueFalla:
        # Fuerza un fallo de predicción para comprobar el contador HTTP 500.
        def predict(self, datos):
            raise RuntimeError("fallo simulado del modelo")

    respuesta_invalida = cliente.post("/predecir", json={"DATE": "2016-04-04"})
    monkeypatch.setattr(api, "modelo", ModeloQueFalla())
    respuesta_servidor = cliente.post("/predecir", json=PETICION)

    resumen = cliente.get("/metricas").json()
    assert respuesta_invalida.status_code == 422
    assert respuesta_servidor.status_code == 500
    assert resumen["errores_validacion"] == 1
    assert resumen["errores_servidor"] == 1


# Comprueba que dos entradas alejadas de la referencia encienden la alerta.
def test_deriva_se_activa_con_ventana_alejada(cliente, monkeypatch):
    referencia = {
        "dia_semana": {"cortes": [3.5], "proporciones": [0.5, 0.5]},
        "tienda_categoria": {
            "categorias": ["CA_1__FOODS", "WI_2__HOUSEHOLD"],
            "proporciones": [0.5, 0.5],
        },
    }
    monkeypatch.setattr(
        api,
        "monitor_deriva",
        MonitorDeriva(referencia, ventana=2, umbral=0.15),
    )
    for fecha in ("2016-04-04", "2016-04-05"):
        respuesta = cliente.post(
            "/predecir",
            json={"DATE": fecha, "STORE_ID": "CA_99", "CAT_ID": "NEW"},
        )
        assert respuesta.status_code == 200

    estado = cliente.get("/deriva").json()
    assert estado["observaciones"] == 2
    assert estado["psi"]["dia_semana"] > 0.15
    assert estado["psi"]["tienda_categoria"] > 0.15
    assert estado["alerta"] is True
