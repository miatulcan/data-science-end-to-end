# Proyecto Walmart: pronóstico por tienda y categoría

El objetivo es la suma diaria de `UNITS` por `DATE`, `STORE_ID` y `CAT_ID`. Las ventas de origen están a nivel de producto en `data/processed/obt_sales.csv` (archivo local excluido de Git). `modelado/preparar_ventas.py` las agrega a la unidad del servicio y `modelado/evaluar_modelos.py` separa entrenamiento, validación y prueba por fecha.

La evaluación de 58 230 filas agregadas eligió Ridge (`alpha=10`) por su MAE de validación **280.5868** frente a **786.4538** de la mediana. En prueba reservada obtuvo MAE **315.4819** frente a **881.5363**. Estos valores están en `modelado/evaluacion_temporal.json`. El antiguo MAE 1.3956 se calculó por producto en una muestra temprana y no se usa como referencia de este servicio.

## Reproducir los entregables de semanas 13 y 14

Desde `psets/proyecto/`, con las dependencias del `requirements.txt` de la raíz del repositorio instaladas y `data/processed/obt_sales.csv` disponible localmente:

```bash
python -m modelado.preparar_ventas
python -m modelado.evaluar_modelos
python -m servicio.registrar_modelo mediana
python -m servicio.registrar_modelo ridge_10
python -m servicio.promover <version_de_ridge>
python -m servicio.exportar_modelo
python -m monitoreo.generar_backtest
python -m monitoreo.desempeno --predicciones ../../data/processed/backtest_predicciones.jsonl --verdad ../../data/processed/ventas_categoria_diaria.csv
python -m monitoreo.simular_deriva
```

El registro MLflow es local: `../../.mlflow/tracking` desde esta carpeta. En esta copia, la versión 1 es la mediana y la 2 es Ridge; el alias `produccion` apunta a la 2. Al repetir el registro, MLflow asigna números nuevos. `modelo.joblib`, `modelo_version.txt`, el almacén MLflow y los CSV/JSONL grandes son artefactos locales regenerables. La API carga la versión exportada; `/salud` y `/predecir` muestran el número, `/metricas` las latencias y errores, y `/deriva` el PSI.

Después de exportar el modelo, construye y ejecuta el servicio desde `psets/proyecto/`:

```bash
docker build -f servicio/Dockerfile -t walmart-prediccion .
docker run --rm -p 8000:8000 walmart-prediccion
```

El contenedor lleva `modelo.joblib`, `modelo_version.txt` y la referencia de deriva; no necesita conectarse a MLflow para responder.

El backtest usa ventas **históricas reales** de 2015-08-05 a 2016-05-22, pero no representa tráfico de producción. La simulación conceptual de deriva sí altera la verdad de forma hipotética y está marcada como tal. Hay explicaciones, métricas, umbrales y límites en [despliegue](docs/despliegue.md) y [monitoreo](docs/monitoreo.md).

El criterio de revisión, ajuste y retirada para el ejercicio 3 de la Semana 15 está en docs/criterio_retirada.md.

Las pruebas del servicio y del cálculo de desempeño se ejecutan con `python -m pytest servicio/test_api.py monitoreo/test_desempeno.py modelado/test_pipeline_proyecto.py modelado/test_preparar_ventas.py`.

Para regenerar las dos diapositivas de la Semana 14, instala `docs/requirements-pdf.txt` y ejecuta `python docs/generar_resultados.py` desde `psets/proyecto/`.
