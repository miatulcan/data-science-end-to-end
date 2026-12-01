# Despliegue del pronóstico de ventas

## Patrón elegido

Elijo predicción por lotes. La predicción ayuda al equipo de inventario a
planificar las cantidades que solicitará para cada tienda y categoría en los
días siguientes. El equipo puede esperar hasta una noche para recibir el
pronóstico de la siguiente jornada, así que la latencia objetivo es de menos
de 24 horas.

## Casos que se predicen

Se predice una combinación de fecha, tienda y categoría. Las fechas futuras y
las combinaciones habilitadas de tienda y categoría se conocen antes de
ejecutar el lote. Por eso se pueden generar todas las predicciones juntas y
guardarlas para que el equipo las consulte después.

## Datos disponibles

Las variables usadas por el pipeline son el año, el número de día del año,
la combinación de tienda y categoría, y las características de calendario.
La fecha futura, la tienda y la categoría están disponibles antes de hacer el
pronóstico. No uso `SELL_PRICE` ni `precio_no_disponible` porque no está
confirmado que se conozcan antes de la fecha pronosticada.

## Qué se pierde al descartar el patrón online

El equipo no recibe una predicción inmediata para una combinación nueva que
aparezca después de generar el lote. Tendría que esperar al siguiente lote o
solicitar una ejecución extraordinaria. Para la planificación diaria, esa
espera es aceptable y evita mantener un servicio de predicción en línea.

## Versionado y registro

El modelo se registra en MLflow con el nombre `pronostico-walmart`. La corrida
final disponible usa la línea base de mediana y tiene MAE de prueba `1.3956`.
El conjunto de entrenamiento original no está en `psets/proyecto/`, así que
`servicio/registrar_modelo.py` registra nuevas versiones del artefacto existente
y conserva el MAE conocido; no afirma reentrenar ni comparar hiperparámetros.

Desde `psets/proyecto/`, apunta MLflow al almacén local y registra dos
versiones independientes del artefacto disponible:

```bash
cd psets/proyecto
export MLFLOW_TRACKING_URI="file://$(realpath ../../.mlflow/tracking)"
python -m servicio.registrar_modelo
python -m servicio.registrar_modelo
python -m servicio.promover <version_elegida>
python -m servicio.exportar_modelo
```

Los números reales de versión los asigna MLflow y pueden no ser `1` y `2` si
el registro ya tenía versiones. El criterio acordado es revisar el MAE en una
validación comparable y promover solo una versión que no empeore el MAE
aprobado; la decisión la toma la persona responsable del modelo junto con el
equipo de inventario. La corrida y su métrica quedan en MLflow, y el alias
`produccion` identifica la decisión vigente. En este checkout, las dos
versiones se crearon desde el mismo artefacto y ambas registran MAE `1.3956`;
no se usaron para afirmar una mejora entre hiperparámetros.

Para revertir, mueve el alias a la versión anterior y vuelve a ejecutar
`python -m servicio.exportar_modelo`; el exportador guarda el artefacto y su
número en `servicio/modelo.joblib` y `servicio/modelo_version.txt`. La imagen
incluye ambos, por lo que no necesita conectarse a MLflow al atender peticiones.
