"""API de predicción de unidades vendidas para el proyecto Walmart."""

import json
import os
import threading
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from modelado.pipeline_proyecto import crear_features_prediccion
from monitoreo.deriva import MonitorDeriva

RUTA_SERVICIO = Path(__file__).resolve().parent
RUTA_MODELO = RUTA_SERVICIO / "modelo.joblib"
RUTA_VERSION = RUTA_SERVICIO / "modelo_version.txt"
RUTA_REFERENCIA_DERIVA = (
    RUTA_SERVICIO.parent / "monitoreo" / "referencia_deriva.json"
)
RUTA_REGISTRO = Path(
    os.environ.get(
        "RUTA_REGISTRO",
        str(RUTA_SERVICIO.parent / "monitoreo" / "predicciones.jsonl"),
    )
)
REGISTRO_BLOQUEO = threading.Lock()
modelo = joblib.load(RUTA_MODELO) if RUTA_MODELO.exists() else None
version_modelo = (
    RUTA_VERSION.read_text(encoding="utf-8").strip()
    if RUTA_VERSION.exists()
    else None
)


class Metricas:
    """Acumula las latencias y los códigos HTTP de las peticiones de predicción."""

    # Inicializa las mediciones y el bloqueo para atender peticiones concurrentes.
    def __init__(self) -> None:
        self.latencias_ms: list[float] = []
        self.codigos: list[int] = []
        self.bloqueo = threading.Lock()

    # Guarda una observación sin intercalar escrituras entre peticiones.
    def registrar(self, latencia_ms: float, codigo: int) -> None:
        with self.bloqueo:
            self.latencias_ms.append(latencia_ms)
            self.codigos.append(codigo)

    # Calcula cantidad de peticiones, errores HTTP y percentiles de latencia.
    def resumen(self) -> dict[str, int | float | None]:
        with self.bloqueo:
            latencias = list(self.latencias_ms)
            codigos = list(self.codigos)

        latencia_p50 = round(float(np.percentile(latencias, 50)), 2) if latencias else None
        latencia_p95 = round(float(np.percentile(latencias, 95)), 2) if latencias else None
        return {
            "peticiones": len(codigos),
            "errores_validacion": sum(codigo == 422 for codigo in codigos),
            "errores_servidor": sum(codigo >= 500 for codigo in codigos),
            "latencia_p50_ms": latencia_p50,
            "latencia_p95_ms": latencia_p95,
        }


metricas = Metricas()
monitor_deriva = None
if RUTA_REFERENCIA_DERIVA.is_file():
    referencia_deriva = json.loads(
        RUTA_REFERENCIA_DERIVA.read_text(encoding="utf-8")
    )
    monitor_deriva = MonitorDeriva(
        referencia_deriva,
        ventana=referencia_deriva.get("ventana", 300),
        umbral=referencia_deriva.get("umbral", 0.15),
    )
app = FastAPI(title="Pronóstico de ventas Walmart")


class EntradaPrediccion(BaseModel):
    """Esquema de entrada con los nombres de columnas del proyecto."""

    model_config = ConfigDict(populate_by_name=True)

    fecha: date = Field(validation_alias="DATE")
    id_tienda: str = Field(validation_alias="STORE_ID", min_length=1)
    id_categoria: str = Field(validation_alias="CAT_ID", min_length=1)


@app.get("/salud")
# Informa si la API está activa, si encontró el modelo y qué versión cargó.
def salud() -> dict[str, bool | str | None]:
    return {
        "estado": "ok",
        "modelo_cargado": modelo is not None,
        "version_modelo": version_modelo,
    }


# Mide latencia y estado solo para las predicciones, incluyendo fallos del servidor.
@app.middleware("http")
async def medir_prediccion(peticion: Request, siguiente):
    if peticion.url.path != "/predecir":
        return await siguiente(peticion)

    inicio = time.perf_counter()
    codigo = 500
    try:
        respuesta = await siguiente(peticion)
        codigo = respuesta.status_code
        return respuesta
    except Exception:
        # Registra el fallo, pero propaga la excepción para que FastAPI responda 500.
        raise
    finally:
        latencia = (time.perf_counter() - inicio) * 1000
        metricas.registrar(latencia, codigo)


# Expone el resumen de errores y latencias acumulado por este proceso.
@app.get("/metricas")
def ver_metricas() -> dict[str, int | float | None]:
    return metricas.resumen()


# Expone el PSI de la ventana actual o un error explícito si falta la referencia.
@app.get("/deriva")
def ver_deriva() -> dict:
    if monitor_deriva is None:
        raise HTTPException(
            status_code=503,
            detail="No está disponible la referencia de deriva.",
        )
    return monitor_deriva.estado()


@app.post("/predecir")
# Calcula features, responde el pronóstico y conserva el registro para evaluarlo después.
def predecir(entrada: EntradaPrediccion) -> dict[str, float | str]:
    if modelo is None or version_modelo is None:
        raise HTTPException(
            status_code=503,
            detail="El modelo o su versión no están cargados; expórtalos desde MLflow.",
        )

    datos = crear_features_prediccion(
        entrada.fecha, entrada.id_tienda, entrada.id_categoria
    )
    unidades = float(modelo.predict(datos)[0])
    if monitor_deriva is not None:
        monitor_deriva.registrar(
            float(entrada.fecha.weekday()),
            str(datos.iloc[0]["tienda_categoria"]),
        )
    salida = {"unidades_estimadas": round(unidades, 2)}
    identificador = uuid.uuid4().hex
    registro = {
        "id_prediccion": identificador,
        "momento": datetime.now(timezone.utc).isoformat(),
        "version_modelo": version_modelo,
        "entrada": {
            "DATE": entrada.fecha.isoformat(),
            "STORE_ID": entrada.id_tienda,
            "CAT_ID": entrada.id_categoria,
        },
        "salida": salida,
    }
    RUTA_REGISTRO.parent.mkdir(parents=True, exist_ok=True)
    with REGISTRO_BLOQUEO:
        with RUTA_REGISTRO.open("a", encoding="utf-8") as archivo:
            archivo.write(json.dumps(registro, ensure_ascii=False) + "\n")

    return {**salida, "version_modelo": version_modelo, "id_prediccion": identificador}
