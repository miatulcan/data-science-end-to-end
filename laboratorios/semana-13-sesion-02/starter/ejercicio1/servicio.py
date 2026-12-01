"""Servicio de prediccion de la tarifa, instrumentado.

Ademas de responder la tarifa, mide cuanto tarda cada prediccion y con
que codigo responde (las metricas del sistema, en /metricas), y guarda
cada prediccion en predicciones.jsonl, para medir despues cuanto se
equivoco el modelo cuando llegue la tarifa cobrada (desempeno.py).

    uvicorn servicio:app --port 8000
"""

import json
import os
import threading
import time
import uuid
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel

from features_taxis import agregar_features
from preparacion_taxis import CATEGORICAS, NUMERICAS, YA_LISTAS

RUTA_MODELO = "modelo_tarifa.joblib"
RUTA_VERSION = "modelo_version.txt"
RUTA_REGISTRO = os.environ.get("RUTA_REGISTRO", "predicciones.jsonl")

modelo = None
version_modelo = None
if os.path.exists(RUTA_MODELO):
    modelo = joblib.load(RUTA_MODELO)
    with open(RUTA_VERSION) as archivo:
        version_modelo = archivo.read().strip()


class Metricas:
    """Las metricas del sistema, en memoria: una latencia y un codigo por
    cada peticion a /predecir."""

    # Inicializa las mediciones del proceso y protege el acceso concurrente.
    def __init__(self):
        self.latencias_ms = []
        self.codigos = []
        self.bloqueo = threading.Lock()

    # Agrega una latencia y su estado HTTP de forma segura.
    def registrar(self, latencia_ms, codigo):
        with self.bloqueo:
            self.latencias_ms.append(latencia_ms)
            self.codigos.append(codigo)

    # Calcula cantidades de solicitudes, errores y percentiles de latencia.
    def resumen(self):
        with self.bloqueo:
            latencias = list(self.latencias_ms)
            codigos = list(self.codigos)

        latencia_p50 = round(np.percentile(latencias, 50), 2) if latencias else None
        latencia_p95 = round(np.percentile(latencias, 95), 2) if latencias else None
        return {
            "peticiones": len(codigos),
            "errores_validacion": sum(codigo == 422 for codigo in codigos),
            "errores_servidor": sum(codigo >= 500 for codigo in codigos),
            "latencia_p50_ms": latencia_p50,
            "latencia_p95_ms": latencia_p95,
        }


metricas = Metricas()
app = FastAPI(title="Tarifa estimada de taxis")


@app.middleware("http")
# Mide latencia y estado HTTP de cada petición de predicción.
async def medir(peticion: Request, siguiente):
    """Corre alrededor de cada peticion: lo que esta antes de call_next
    pasa antes de la ruta, y lo que esta despues, cuando ya hay respuesta."""
    if peticion.url.path != "/predecir":
        return await siguiente(peticion)
    inicio = time.perf_counter()
    codigo = 500
    try:
        respuesta = await siguiente(peticion)
        codigo = respuesta.status_code
        return respuesta
    except Exception:
        # Registra el fallo del servidor sin ocultar la excepción original.
        raise
    finally:
        latencia = (time.perf_counter() - inicio) * 1000
        metricas.registrar(latencia, codigo)


class Viaje(BaseModel):
    """Lo que la app sabe de un viaje antes de que empiece."""
    fecha_hora_inicio: datetime
    zona_origen: str
    zona_destino: str
    distancia_km: float | None = None
    pasajeros: float | None = None
    metodo_pago: str | None = None


@app.get("/salud")
# Informa si el modelo está disponible y qué versión está cargada.
def salud():
    """Informa si el modelo está disponible y qué versión está cargada."""
    return {"estado": "ok", "modelo_cargado": modelo is not None, "version_modelo": version_modelo}


@app.get("/metricas")
# Devuelve el resumen de latencia y errores acumulado.
def ver_metricas():
    """Devuelve el resumen de latencia y errores de predicción."""
    return metricas.resumen()


@app.post("/predecir")
# Calcula la tarifa y conserva los datos necesarios para auditar el resultado.
def predecir(viaje: Viaje):
    """Predice una tarifa, la responde y registra sus datos para auditoría."""
    datos = agregar_features(pd.DataFrame([viaje.model_dump()]))
    tarifa = round(float(modelo.predict(datos[NUMERICAS + YA_LISTAS + CATEGORICAS])[0]), 2)
    id_prediccion = uuid.uuid4().hex
    registro_predicciones = {
        'id_prediccion': id_prediccion,
        'momento': datetime.now().isoformat(),
        'version_modelo': version_modelo,
        **viaje.model_dump(mode="json"),
        'tarifa_estimada': tarifa,
    }

    os.makedirs(os.path.dirname(os.path.abspath(RUTA_REGISTRO)), exist_ok=True)
    with open(RUTA_REGISTRO, 'a') as archivo:
        archivo.write(json.dumps(registro_predicciones) + '\n')

    return {"id_prediccion": id_prediccion, "tarifa_estimada": tarifa, "version_modelo": version_modelo}
