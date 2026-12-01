# Proyecto Walmart

## Servicio de predicción

El proyecto estima las unidades (`UNITS`) por fecha, tienda y categoría. La
corrida MLflow disponible en este entorno usa el modelo final de línea base
(`DummyRegressor` con mediana), con MAE de prueba 1.3956.

### Cómo correr el servicio

MLflow no necesita una cuenta si se usa su almacén local. En este checkout se
guardó el artefacto de la corrida final disponible en el almacén local
`.mlflow/tracking`, con ID
`c01da7c8436b4202947cad369a7c3c64`. Es el mismo `Pipeline` recuperado del
artefacto de la corrida original, re-registrado porque el registro original
no tenía su base de seguimiento ni el metadato `MLmodel`.

Desde la raíz del repositorio, exporta el modelo:

```bash
cd psets/proyecto
export MLFLOW_TRACKING_URI="file://$(realpath ../../.mlflow/tracking)"
python servicio/exportar_modelo.py
```

Si el modelo está en otro almacén local o servidor MLflow, define
`MLFLOW_TRACKING_URI` antes de exportar. El exportador carga el alias
`pronostico-walmart@produccion` y guarda tanto el artefacto como su versión.
El servicio carga `servicio/modelo.joblib` y
`servicio/modelo_version.txt`; ambos se regeneran y no se suben a Git.

Construye y levanta el contenedor desde `psets/proyecto/`:

```bash
docker build -f servicio/Dockerfile -t walmart-prediccion .
docker run --rm -p 8000:8000 walmart-prediccion
```

Ejemplo de petición:

```bash
curl -X POST http://localhost:8000/predecir \
  -H "Content-Type: application/json" \
  -d '{"DATE":"2016-04-04","STORE_ID":"CA_1","CAT_ID":"FOODS"}'
```

Respuesta del modelo final disponible:

```json
{"unidades_estimadas": 0.0, "version_modelo": "1", "id_prediccion": "<id generado>"}
```

### Versionado y monitoreo

El modelo se registra como `pronostico-walmart`; los pasos para crear
versiones, mover el alias `produccion` y exportar el número de versión están
en [`docs/despliegue.md`](docs/despliegue.md). El contenedor necesita el
artefacto y `modelo_version.txt`, pero no una conexión en vivo a MLflow.

Las métricas de sistema están disponibles en `/metricas`, y el registro JSONL
y el cálculo por semana/versión se describen en
[`docs/monitoreo.md`](docs/monitoreo.md).

La ruta `/deriva` compara las últimas 300 solicitudes con la referencia de
`monitoreo/referencia_deriva.json`. Para regenerar la referencia y ver la
simulación didáctica, ejecuta `python -m monitoreo.simular_deriva` desde
`psets/proyecto`; sus ventanas y etiquetas son sintéticas porque el conjunto
de entrenamiento y las ventas de prueba no están en este repositorio.
