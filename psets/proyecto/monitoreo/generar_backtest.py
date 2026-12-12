import json
from pathlib import Path

import joblib
import pandas as pd

from modelado.evaluar_modelos import COLUMNAS, MODELOS, RAIZ, cargar, dividir
from monitoreo.desempeno import mae_por_categoria, mae_por_categoria_y_semana, mae_por_semana, preparar_predicciones


DESTINO = RAIZ / "data" / "processed" / "backtest_predicciones.jsonl"
SALIDA_SEMANAL = Path(__file__).resolve().parent / "resultados_mae_semanal.csv"
SALIDA_GRUPOS = Path(__file__).resolve().parent / "resultados_mae_grupos.csv"
SALIDA_GRUPOS_SEMANAL = Path(__file__).resolve().parent / "resultados_mae_grupos_semanal.csv"


# Genera las predicciones retrospectivas y sus resúmenes de monitoreo.
def generar() -> Path:
    _, _, prueba = dividir(cargar())
    modelo = joblib.load(MODELOS / "ridge_10.joblib")
    predichas = modelo.predict(prueba[COLUMNAS])
    registros = []
    with DESTINO.open("w", encoding="utf-8") as archivo:
        for indice, (fila, prediccion) in enumerate(zip(prueba.itertuples(index=False), predichas), start=1):
            registro = {
                "id_prediccion": f"backtest-{indice}",
                "momento": fila.DATE.isoformat(),
                "version_modelo": "backtest-ridge_10",
                "entrada": {"DATE": fila.DATE.date().isoformat(), "STORE_ID": fila.STORE_ID, "CAT_ID": fila.CAT_ID},
                "salida": {"unidades_estimadas": round(float(prediccion), 2)},
            }
            registros.append(registro)
            archivo.write(json.dumps(registro, ensure_ascii=False) + "\n")
    predicciones = preparar_predicciones(pd.DataFrame(registros))
    verdad = pd.read_csv(RAIZ / "data" / "processed" / "ventas_categoria_diaria.csv")
    mae_por_semana(predicciones, verdad).to_csv(SALIDA_SEMANAL)
    mae_por_categoria(predicciones, verdad).to_csv(SALIDA_GRUPOS)
    mae_por_categoria_y_semana(predicciones, verdad).to_csv(SALIDA_GRUPOS_SEMANAL)
    print(f"{len(prueba)} predicciones históricas: {DESTINO}")
    print(f"Resúmenes: {SALIDA_SEMANAL}, {SALIDA_GRUPOS}, {SALIDA_GRUPOS_SEMANAL}")
    return DESTINO


if __name__ == "__main__":
    generar()
