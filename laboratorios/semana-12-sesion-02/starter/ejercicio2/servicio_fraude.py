"""Servicio de evaluacion de pagos: decide, en el momento del pago, si va a
revision manual. Para levantarlo desde esta carpeta, despues de
python entrenar_fraude.py:

    uvicorn servicio_fraude:app --port 8000
"""

import os
from datetime import datetime

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from preparacion_pagos import agregar_features, columnas

RUTA_MODELO = os.environ.get("RUTA_MODELO", "modelo_fraude.joblib")
UMBRAL = 0.10

modelo = None
if os.path.exists(RUTA_MODELO):
    modelo = joblib.load(RUTA_MODELO)

app = FastAPI(title="Evaluacion de pagos")


class Pago(BaseModel):
    """Lo que la app sabe de un pago en el momento de cobrarlo."""
    # Todos los datos son obligatorios; la fecha debe poder convertirse a datetime.
    fecha_hora: datetime
    metodo: str
    monto: float
    distancia_km: float
    tarjeta_nueva: int
    intentos_fallidos: int
    viajes_previos: int


@app.get("/salud")
# Informa si la API esta activa y si encontro el modelo al iniciar.
def salud():
    return {"estado": "ok", "modelo_cargado": modelo is not None}


@app.post("/evaluar_pago")
# Calcula el riesgo de fraude y decide si el pago debe revisarse.
def evaluar_pago(pago: Pago):
    # Prepara el pago y extrae la probabilidad de la clase de fraude.
    datos_pago = pd.DataFrame([pago.model_dump()])
    datos_preparados = agregar_features(datos_pago)
    probabilidad = float(
        modelo.predict_proba(columnas(datos_preparados))[0][1]
    )

    # Decide si el pago va a revision: revisar vale True cuando la
    # probabilidad alcanza UMBRAL.
    revisar = probabilidad >= UMBRAL

    return {"probabilidad_fraude": round(probabilidad, 4), "revisar": revisar}
