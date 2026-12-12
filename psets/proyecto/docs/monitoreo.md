# Monitoreo del pronóstico Walmart

## Qué se mide y cuándo

La unidad es una predicción de unidades **por fecha, tienda y categoría**. `/predecir` guarda en `monitoreo/predicciones.jsonl` el ID, momento, versión, las tres claves y la salida. `monitoreo/desempeno.py` une esas claves con ventas agregadas y calcula el MAE por semana y versión, además del MAE por categoría. El archivo histórico de ventas ya existe en `data/processed/obt_sales.csv`; `modelado/preparar_ventas.py` lo agrega antes de la unión. El repositorio no contiene tráfico real de producción ni su registro de predicciones.

| Métrica | Tipo | Fuente | Disponibilidad | Alerta o uso |
|---|---|---|---|---|
| Disponibilidad/modelo cargado | Sistema | `/salud` | Inmediata | Cualquier fallo; activar proceso manual |
| Latencia p50/p95 | Sistema | Middleware, `/metricas` | Inmediata | p95 > 500 ms durante 5 min (umbral operativo provisional) |
| Errores 422 y 5xx | Sistema | Middleware, `/metricas` | Inmediata | 422 > 1% en 15 min; 5xx > 0.1% en 5 min |
| Combinaciones nuevas y porcentaje de pronósticos cero/negativos | Señal temprana | JSONL, `desempeno.py` | Antes de las ventas reales | Revisar combinaciones nuevas; negativos > 0%; cambios de ceros > 10 puntos frente a cuatro semanas comparables |
| MAE semanal por versión | Desempeño | JSONL + `UNITS` agregadas | Al cerrar y cargar las ventas | Referencia de prueba **315.4819**; revisar si MAE > **473.2229** (= 1.5 veces) |
| MAE por categoría | Impacto por grupo | Mismas predicciones y ventas | Con la verdad | Mostrar solo grupos con al menos 30 casos; investigar brechas frente al total |
| PSI de día de semana y tienda-categoría | Datos | `/deriva` y referencia de entrenamiento | Tras 300 solicitudes | Alerta si cualquiera supera **0.1188**; exige investigar, no demuestra peor exactitud |

No hay un plazo documentado para la llegada de `UNITS` en operación: el MAE debe esperar a ventas cerradas. Hasta entonces, entradas, salidas, errores y latencia son señales tempranas, no una medición de acierto. La primera semana de un JSONL nuevo aparece con 100% de combinaciones «nuevas» por arranque del historial; no debe tratarse como alerta de negocio.

## Evaluación retrospectiva con verdad histórica

Se generaron **8 760 predicciones fuera de entrenamiento y validación** para 2015-08-05 a 2016-05-22. Son predicciones retrospectivas del modelo Ridge elegido en validación, etiquetadas `backtest-ridge_10`; no son solicitudes atendidas por la API en 2026. El registro reproducible se escribe en `data/processed/backtest_predicciones.jsonl`, fuera de Git. Con la verdad agregada, `desempeno.py` produjo 42 semanas: MAE mediano semanal **313.9034**, mínimo **255.0034** y máximo **478.8084**. Solo la semana de **2015-12-21** superó 473.2229; no hubo dos semanas consecutivas sobre ese valor. Eso sugiere revisión puntual, no prueba un incidente de producción.

Los 42 valores semanales, el resumen por categoría y el desglose semanal por categoría quedan en `monitoreo/resultados_mae_semanal.csv`, `monitoreo/resultados_mae_grupos.csv` y `monitoreo/resultados_mae_grupos_semanal.csv`, generados por `monitoreo/generar_backtest.py`. El desglose semanal permite aplicar el mínimo de 30 casos y revisar la condición específica de FOODS descrita en `docs/criterio_retirada.md`.

El MAE en prueba por categoría fue **513.00 FOODS** (2 920 casos), **271.68 HOBBIES** (2 920) y **161.77 HOUSEHOLD** (2 920), frente al MAE global **315.4819**. En FOODS, el promedio de los errores de subestimación, contando cero en los demás casos, fue 256.71 unidades por caso. Este grupo merece examen porque subestimar demanda puede causar faltantes; el MAE solo no mide dinero perdido ni demuestra que ocurrieron faltantes.

Para reproducir desde `psets/proyecto/`:

```bash
python -m modelado.preparar_ventas
python -m modelado.evaluar_modelos
python -m monitoreo.generar_backtest
python -m monitoreo.desempeno --predicciones ../../data/processed/backtest_predicciones.jsonl --verdad ../../data/processed/ventas_categoria_diaria.csv
```

## Deriva: calibración con datos de prueba

`monitoreo/simular_deriva.py` usa la distribución del entrenamiento como referencia y **200 ventanas consecutivas reales de validación**, de 300 casos cada una y alineadas con el límite diario del lote. Calibra el PSI máximo de dos entradas que usa el modelo: día de semana y combinación tienda-categoría. El percentil 95 fue **0.1188**; ninguna de esas ventanas normales lo superó estrictamente. Se eligió día de semana en lugar de `D_NUM` bruto porque la fecha avanza siempre: comparar fechas futuras con fechas antiguas señalaría deriva aunque el patrón semanal no cambiara. La referencia reproducible está en `monitoreo/referencia_deriva.json` y `/deriva` aplica el mismo cálculo a la ventana actual de 300 solicitudes.

| Escenario, 300 casos | PSI día de semana | PSI tienda-categoría | MAE | ¿Alerta PSI? |
|---|---:|---:|---:|---|
| Ventana normal consecutiva del período de prueba, ventas observadas | 0.1188 | 0.0000 | 284.0232 | No |
| Mezcla solo FOODS del período de prueba, ventas observadas | 0.0255 | 4.6082 | 515.7212 | Sí |
| Mismas entradas de la ventana normal; verdad hipotética +800 unidades | 0.1188 | 0.0000 | 702.3713 | No |

El segundo escenario cambia la mezcla usando **casos reales**, pero es una selección artificial de solo FOODS; la alerta no prueba por sí sola una causa. El tercero es una simulación explícita de deriva conceptual: las entradas y su PSI son idénticos a la ventana normal, mientras el error empeora. Así, una alerta PSI requiere investigar datos y esperar la verdad antes de cambiar el modelo; un MAE alto sin PSI exige buscar cambios en demanda, promociones o disponibilidad que las features no representan.

La calibración reproduce el orden diario del lote histórico. Conviene repetirla con lotes y ventas **de la operación actual** antes de usar 0.1188 como umbral contractual, porque una mezcla nueva de tiendas o la pérdida de días cambia la distribución esperada. Las ventanas del monitor viven en memoria y se reinician con el proceso; tampoco reemplazan el historial persistente del JSONL.
