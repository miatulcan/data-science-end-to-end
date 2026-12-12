# Despliegue y registro del pronóstico Walmart

## Unidad y datos

Cada predicción corresponde a una **fecha, tienda y categoría**; el objetivo es la suma de `UNITS` de todos los productos de esa combinación. `data/processed/obt_sales.csv` contiene filas por producto y no se puede unir directamente al registro del servicio. `python -m modelado.preparar_ventas`, desde `psets/proyecto/`, genera `data/processed/ventas_categoria_diaria.csv` con una sola fila por clave. Ambos CSV son locales y están excluidos de Git.

El trabajo de Semana 9/10 evaluó 20 000 productos tomados del primer bloque físico del origen. Su MAE de 1.3956 **no es comparable** con el servicio por categoría. La evaluación actual usa las 58 230 combinaciones diarias agregadas y fechas separadas: entrenamiento 2011-01-29 a 2014-10-17 (40 740 filas), validación 2014-10-18 a 2015-08-04 (8 730), prueba 2015-08-05 a 2016-05-22 (8 760). El conjunto de prueba se reservó hasta elegir el candidato con validación.

| Candidato | MAE validación (unidades por categoría/día) | MAE prueba |
|---|---:|---:|
| Mediana constante | 786.4538 | 881.5363 |
| Ridge, alpha 10 | **280.5868** | **315.4819** |

Los resultados reproducibles están en `modelado/evaluacion_temporal.json`. Se elige Ridge por el menor MAE de validación; el MAE de prueba 315.4819 es la referencia de monitoreo para esta unidad. No se afirma que estos datos históricos sean ventas de producción de 2026.

## Patrón y versión

El uso de negocio es un lote diario para planificación de inventario; los casos futuros se conocen antes de ejecutarlo. La API `/predecir` muestra el mismo artefacto y permite instrumentar el servicio en los laboratorios. Una ejecución del lote puede usar el pipeline exportado y conservar `DATE`, `STORE_ID`, `CAT_ID`, predicción y versión para evaluar después.

MLflow registra el modelo como `pronostico-walmart`. En el almacén local `.mlflow/tracking` se registraron dos versiones: **1 = mediana** y **2 = Ridge**. El alias `produccion` apunta a la versión **2**. Cada corrida conserva candidato, unidad y ambos MAE; `promover.py` guarda la decisión en el alias y en la etiqueta `decision_produccion`.

Para reproducir desde `psets/proyecto/` con las dependencias instaladas:

```bash
python -m modelado.preparar_ventas
python -m modelado.evaluar_modelos
python -m servicio.registrar_modelo mediana
python -m servicio.registrar_modelo ridge_10
python -m servicio.promover <version_de_ridge>
python -m servicio.exportar_modelo
```

MLflow crea un número nuevo cada vez que se registra un candidato; consulta los resultados antes de promover. El almacén local y `servicio/modelo.joblib` se regeneran y no se suben a Git. El exportador copia el modelo del alias y su número a `servicio/modelo_version.txt`; la imagen del servicio incluye ambos, así que no necesita conectarse a MLflow para predecir. `/salud`, `/predecir` y el JSONL identifican la versión usada.

Una versión nueva solo se promueve tras comparar su MAE en el **mismo objetivo, unidad y corte temporal**, revisar los grupos afectados y obtener aprobación de la persona responsable del modelo y de Operaciones/Inventario. Para revertir, mover `produccion` a la versión anterior, volver a exportar y desplegar la nueva imagen. Como la mediana tiene peor MAE, no se la presenta como mejora: el proceso manual de planificación es la alternativa segura si la versión 2 debe retirarse.
