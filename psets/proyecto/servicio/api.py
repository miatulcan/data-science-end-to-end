"""API de predicción de unidades vendidas para el proyecto Walmart."""

from datetime import date
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from modelado.pipeline_proyecto import crear_features_prediccion

RUTA_MODELO = Path(__file__).resolve().parent / "modelo.joblib"
modelo = joblib.load(RUTA_MODELO) if RUTA_MODELO.exists() else None

app = FastAPI(title="Pronóstico de ventas Walmart")


class EntradaPrediccion(BaseModel):
    """Esquema de entrada con los nombres de columnas del proyecto."""

    model_config = ConfigDict(populate_by_name=True)

    fecha: date = Field(validation_alias="DATE")
    id_tienda: str = Field(validation_alias="STORE_ID", min_length=1)
    id_categoria: str = Field(validation_alias="CAT_ID", min_length=1)


@app.get("/salud")
# Informa si la API está activa y si encontró el modelo al iniciar.
def salud() -> dict[str, bool | str]:
    return {"estado": "ok", "modelo_cargado": modelo is not None}


@app.post("/predecir")
# Calcula las features de una fecha/tienda/categoría y devuelve las unidades estimadas.
def predecir(entrada: EntradaPrediccion) -> dict[str, float]:
    if modelo is None:
        raise HTTPException(
            status_code=503, detail="El modelo no está cargado; expórtalo desde MLflow."
        )

    datos = crear_features_prediccion(
        entrada.fecha, entrada.id_tienda, entrada.id_categoria
    )
    unidades = float(modelo.predict(datos)[0])
    return {"unidades_estimadas": round(unidades, 2)}
