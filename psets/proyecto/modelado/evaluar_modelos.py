"""Evaluación temporal reproducible del pronóstico diario por tienda/categoría."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from modelado.pipeline_proyecto import construir_preparacion


RAIZ = Path(__file__).resolve().parents[3]
DATOS = RAIZ / "data" / "processed" / "ventas_categoria_diaria.csv"
SALIDA = Path(__file__).resolve().parent / "evaluacion_temporal.json"
MODELOS = RAIZ / "data" / "processed" / "modelos_walmart"
CLAVES = ["DATE", "STORE_ID", "CAT_ID"]
COLUMNAS = ["YEAR", "D_NUM", "tienda_categoria", "es_fin_de_semana", "dia_sin", "dia_cos"]
INICIO_D_NUM = pd.Timestamp("2011-01-28")


def cargar() -> pd.DataFrame:
    datos = pd.read_csv(DATOS, parse_dates=["DATE"])
    if datos.duplicated(CLAVES).any():
        raise ValueError("Hay más de una fila por fecha, tienda y categoría")
    fecha = datos.DATE
    dia_semana = fecha.dt.dayofweek
    datos["YEAR"] = fecha.dt.year
    datos["D_NUM"] = (fecha - INICIO_D_NUM).dt.days
    datos["tienda_categoria"] = datos.STORE_ID + "__" + datos.CAT_ID
    datos["es_fin_de_semana"] = (dia_semana >= 5).astype(int)
    datos["dia_sin"] = np.sin(2 * np.pi * dia_semana / 7)
    datos["dia_cos"] = np.cos(2 * np.pi * dia_semana / 7)
    return datos.sort_values(CLAVES).reset_index(drop=True)


def dividir(datos: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fechas = np.sort(datos.DATE.unique())
    if len(fechas) < 10:
        raise ValueError("Se necesitan suficientes días para una división temporal")
    corte_validacion = fechas[int(len(fechas) * 0.7)]
    corte_prueba = fechas[int(len(fechas) * 0.85)]
    return (
        datos[datos.DATE < corte_validacion].copy(),
        datos[(datos.DATE >= corte_validacion) & (datos.DATE < corte_prueba)].copy(),
        datos[datos.DATE >= corte_prueba].copy(),
    )


def evaluar() -> dict:
    datos = cargar()
    entrenamiento, validacion, prueba = dividir(datos)
    resultados = []
    MODELOS.mkdir(parents=True, exist_ok=True)
    for nombre, estimador in [
        ("mediana", DummyRegressor(strategy="median")),
        ("ridge_10", Ridge(alpha=10.0)),
    ]:
        modelo = Pipeline([("preparar", construir_preparacion()), ("modelo", estimador)])
        modelo.fit(entrenamiento[COLUMNAS], entrenamiento.UNITS)
        fila = {"nombre": nombre}
        for etiqueta, segmento in [("validacion", validacion), ("prueba", prueba)]:
            fila[f"mae_{etiqueta}"] = round(float(mean_absolute_error(
                segmento.UNITS, modelo.predict(segmento[COLUMNAS])
            )), 4)
        joblib.dump(modelo, MODELOS / f"{nombre}.joblib")
        resultados.append(fila)

    elegido = min(resultados, key=lambda fila: fila["mae_validacion"])["nombre"]
    resumen = {
        "unidad": "DATE, STORE_ID, CAT_ID; UNITS=sum(UNITS de productos)",
        "origen": str(DATOS.relative_to(RAIZ)).replace("\\", "/"),
        "filas": {"entrenamiento": len(entrenamiento), "validacion": len(validacion), "prueba": len(prueba)},
        "fechas": {
            "entrenamiento": [str(entrenamiento.DATE.min().date()), str(entrenamiento.DATE.max().date())],
            "validacion": [str(validacion.DATE.min().date()), str(validacion.DATE.max().date())],
            "prueba": [str(prueba.DATE.min().date()), str(prueba.DATE.max().date())],
        },
        "resultados": resultados,
        "elegido_por_validacion": elegido,
        "mae_referencia_prueba": next(f["mae_prueba"] for f in resultados if f["nombre"] == elegido),
    }
    SALIDA.write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    return resumen


if __name__ == "__main__":
    evaluar()
