"""Calibra la alerta con ventas reales y simula dos cambios controlados.

La ventana de deriva de datos usa solo ventas FOODS del período de prueba.
La deriva conceptual conserva las entradas y suma 800 unidades a la verdad;
ese último escenario es una intervención hipotética, no una venta observada.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from modelado.evaluar_modelos import COLUMNAS, MODELOS, cargar, dividir
from monitoreo.deriva import MonitorDeriva, proporciones_categoricas, proporciones_numericas


CARPETA = Path(__file__).resolve().parent
RUTA_REFERENCIA = CARPETA / "referencia_deriva.json"
RUTA_RESULTADOS = CARPETA / "resultados_deriva.json"
VENTANA = 300
NUMERO_VENTANAS = 200
CORTES_DIA = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]


def entradas(tabla: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "dia_semana": tabla.DATE.dt.dayofweek.astype(float),
        "tienda_categoria": tabla.tienda_categoria,
    })


def referencia_de(entrenamiento: pd.DataFrame) -> dict:
    actual = entradas(entrenamiento)
    categorias = sorted(actual.tienda_categoria.unique().tolist())
    return {
        "dia_semana": {
            "cortes": CORTES_DIA,
            "proporciones": proporciones_numericas(actual.dia_semana, CORTES_DIA).tolist(),
        },
        "tienda_categoria": {
            "categorias": categorias,
            "proporciones": proporciones_categoricas(actual.tienda_categoria, categorias).tolist(),
        },
    }


def medir(tabla: pd.DataFrame, referencia: dict, umbral: float) -> dict:
    monitor = MonitorDeriva(referencia, ventana=len(tabla), umbral=umbral)
    for dia, combinacion in entradas(tabla).itertuples(index=False, name=None):
        monitor.registrar(float(dia), str(combinacion))
    return monitor.estado()


def escenario(nombre: str, tabla: pd.DataFrame, modelo, referencia: dict, umbral: float,
              desplazamiento: float = 0) -> dict:
    estado = medir(tabla, referencia, umbral)
    return {
        "escenario": nombre,
        "casos": len(tabla),
        "psi": estado["psi"],
        "mae": round(float(mean_absolute_error(
            tabla.UNITS + desplazamiento, modelo.predict(tabla[COLUMNAS])
        )), 4),
        "alerta": estado["alerta"],
        "verdad_modificada": bool(desplazamiento),
    }


def main() -> dict:
    entrenamiento, validacion, prueba = dividir(cargar())
    modelo = joblib.load(MODELOS / "ridge_10.joblib")
    referencia = referencia_de(entrenamiento)

    rng = np.random.default_rng(42)
    maximos = []
    # El lote procesa las 30 combinaciones de un día antes de pasar al siguiente.
    # Las ventanas normales empiezan en un límite diario, como en operación.
    inicios = rng.choice(
        np.arange(0, len(validacion) - VENTANA + 1, 30),
        size=NUMERO_VENTANAS, replace=False,
    )
    for inicio in inicios:
        muestra = validacion.iloc[inicio:inicio + VENTANA]
        maximos.append(max(medir(muestra, referencia, 0)["psi"].values()))
    umbral = round(float(np.percentile(maximos, 95)), 4)
    referencia.update({"ventana": VENTANA, "umbral": umbral,
                       "calibracion": "200 ventanas consecutivas de validación alineadas al lote diario; percentil 95 del PSI máximo"})

    normal = prueba.iloc[300:300 + VENTANA]
    alimentos = prueba[prueba.CAT_ID.eq("FOODS")].sample(VENTANA, random_state=17)
    escenarios = [
        escenario("normal", normal, modelo, referencia, umbral),
        escenario("mezcla solo FOODS", alimentos, modelo, referencia, umbral),
        escenario("demanda +800 con entradas iguales", normal, modelo, referencia, umbral, 800),
    ]
    resultados = {
        "fuente": "ventas históricas agregadas; validación 2014-10-18 a 2015-08-04; prueba 2015-08-05 a 2016-05-22",
        "ventanas_normales": NUMERO_VENTANAS,
        "umbral": umbral,
        "tasa_alerta_normal_validacion": round(float(np.mean(np.array(maximos) > umbral)), 4),
        "escenarios": escenarios,
    }
    RUTA_REFERENCIA.write_text(json.dumps(referencia, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    RUTA_RESULTADOS.write_text(json.dumps(resultados, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(resultados, indent=2, ensure_ascii=False))
    return resultados


if __name__ == "__main__":
    main()
