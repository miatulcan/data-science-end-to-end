# Semana 13, Sesión 1: Despliegue en producción: versionado y registro de modelos

> Objetivo de la sesión: versionar y registrar el modelo desplegado de tu proyecto, explicando qué problema resuelve un registro de modelos frente a sobrescribir el mismo archivo cada vez que se reentrena.

**Lectura previa de esta sesión:** ["What Is Model Governance?"](https://www.ibm.com/think/topics/model-governance), IBM.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 10: Infrastructure and Tooling for MLOps.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El registro de modelos es parte del mismo servidor de MLflow que usas desde la Semana 11: se levanta solo al iniciar el Codespace, en el puerto 5050 (si no responde, `bash .devcontainer/mlflow-server.sh`). Los scripts lo encuentran por la variable `MLFLOW_TRACKING_URI`. Los laboratorios de hoy son scripts.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la gobernanza de modelos, y qué componentes la forman?**

Es el conjunto de controles y responsabilidades que cubre todo el ciclo de vida de un modelo para que sea transparente, repetible, confiable y se use conforme a su propósito. Incluye desarrollo y documentación, inventario central, validación y backtesting, despliegue y monitoreo continuos, y roles y flujos de trabajo claros.

**El artículo pide un inventario central de modelos. ¿Qué datos tendría que tener ese inventario sobre cada modelo, y para qué los necesita alguien que no lo entrenó?**

Como mínimo: nombre e identificador/versiones, propósito, responsable, metodología, datos y supuestos, métricas y resultados de validación, riesgos, estado del ciclo de vida y ubicación del artefacto. Así otra persona puede saber qué modelo está activo, si es apropiado para un caso, qué evidencia lo respalda y cómo reproducirlo, auditarlo o retirarlo sin depender de quien lo entrenó.

## Pregunta de apertura

La sesión pasada, tu servicio cargaba `modelo.joblib`. Si la semana que viene reentrenas y vuelves a exportar, el archivo se reemplaza. Si mañana un usuario reclama por una predicción de hoy, ¿cómo sabrías qué modelo la produjo? ¿Y cómo volverías al modelo anterior si el nuevo resulta peor?

Guardaría cada artefacto como una versión inmutable en MLflow, ligada a su corrida, métricas y configuración. También registraría la versión junto a cada predicción y su fecha para rastrear qué modelo la produjo. Para revertir, movería el alias `produccion` a una versión anterior y volvería a desplegar/exportar esa versión.

## Ejercicio 1: la tarifa, con registro

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). Es el servicio de la tarifa de la sesión pasada, ahora con el modelo en el registro de MLflow en vez de un archivo. [`registrar_modelo.py`](./starter/ejercicio1/registrar_modelo.py) entrena la red neuronal con el número de neuronas que le pases y la registra como una versión nueva del modelo `tarifa-taxis`. [`promover.py`](./starter/ejercicio1/promover.py) pone el alias `produccion` en la versión que le pases. [`versiones.py`](./starter/ejercicio1/versiones.py) lista las versiones con su error y sus alias (no lo modifiques). [`servicio.py`](./starter/ejercicio1/servicio.py) carga la versión que tiene el alias `produccion`. Los 4 `TODO`: registrar, promover, cargar desde el registro y responder qué versión calculó cada tarifa.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python registrar_modelo.py 64
python versiones.py
python promover.py 1
pytest -v
```

**Respuesta 1 (antes de los TODO):** `registrar_modelo.py` dice `Version None`, `versiones.py` no imprime nada y `promover.py` termina con un error. ¿Qué dice el error, y qué te dice sobre lo que hay en el registro?

`promover.py` informa `Registered Model with name=tarifa-taxis not found`. No hay un modelo registrado con ese nombre (ni versiones a las que asignar el alias), así que la promoción no puede completarse.

**Respuesta 2 (TODO 1):** registra dos versiones, una con 64 neuronas y otra con 8. Antes de correr `versiones.py`, ¿cuántas versiones esperas ver, y qué pasó con la primera cuando registraste la segunda?

Se esperan dos versiones. La segunda no reemplaza ni borra la primera: MLflow conserva ambas con su propia corrida, métrica y número, y permite comparar o volver a seleccionar cualquiera.

**Respuesta 3 (TODO 2 y 3):** pon `produccion` en la versión 2 y levanta el servicio (`uvicorn servicio:app --port 8000`). ¿Qué versión dice `/salud`? Ahora mueve el alias a la versión 1 sin reiniciar uvicorn: ¿qué versión responde el servicio? ¿Y después de reiniciarlo?

Al promover la versión 2, `/salud` informa `version_modelo: 2`. Si el alias se mueve a la versión 1, el proceso que ya está corriendo sigue usando la 2, porque cargó el modelo al iniciar. Después de reiniciar uvicorn, carga y responde con la versión 1.

**Respuesta 4 (TODO 4):** las pruebas usan un modelo de prueba y una versión inventada, `"7"`, sin servidor de MLflow. ¿Qué prueba falla antes del `TODO 4`, y qué comprueba que el `/salud` no comprobaba?

Falla `test_cada_prediccion_dice_que_version_la_calculo`: antes del TODO 4, la respuesta de `/predecir` no incluye `version_modelo`. La prueba verifica la trazabilidad de cada tarifa; `/salud` solo comprobaba qué versión estaba cargada, no que la respuesta de una predicción identificara la versión usada.

**Lo que respondió el servicio:**

Versión 2: `{"tarifa_estimada": 69.98, "version_modelo": "2"}`. Versión 1, después de reiniciar el servicio: `{"tarifa_estimada": 70.07, "version_modelo": "1"}`.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el ciclo de vida del modelo de fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El equipo de fraude entrena modelos candidatos cada tanto, y quiere una regla: una versión llega a `produccion` solo si detecta más fraudes (mayor recall al umbral de 0.10) que la que está ahí. [`ciclo_fraude.py`](./starter/ejercicio2/ciclo_fraude.py) entrena tres candidatos, registra cada uno y decide si lo promueve. Los pasos 1 a 3 tienen `TODO`: registrar una versión con sus métricas, leer la métrica de una versión y averiguar qué versión está en producción. Los pasos 4 (decidir y mover el alias) y 5 (etiquetar la versión con el resultado) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python ciclo_fraude.py`.

**Respuesta 1:** ¿qué versión quedó en producción, y por qué no la última que se registró?

Quedó en producción la versión 2 (gradient boosting), con recall `0.661`. La última registrada, versión 3, tuvo recall `0.102`, menor que la de producción, por lo que la regla de promoción la rechazó aunque su precision fuera mayor.

**Respuesta 2:** la regresión logística muy regularizada tiene la mayor precisión de las tres. ¿Por qué la regla la rechazó? ¿Qué tendría que cambiar en la regla si la empresa decide que las falsas alarmas cuestan más que los fraudes no detectados?

La versión 3 maximizó precision (`0.667`), pero su recall fue solo `0.102`: dejó sin detectar muchos fraudes. La regla prioriza recall porque el objetivo actual es detectar más fraudes. Si las falsas alarmas cuestan más, la empresa debería optimizar precision o, mejor, una métrica de costo esperado que pondere falsos positivos y falsos negativos; también tendría que reevaluar el umbral.

**Respuesta 3:** abre el modelo `fraude-pagos` en la interfaz de MLflow (puerto 5050, pestaña **Models**). Si dentro de un mes alguien pregunta por qué la versión 3 nunca llegó a producción, ¿dónde está la respuesta?

En el registro de MLflow, en los detalles de la versión 3 y su corrida: aparecen recall `0.102`, precision `0.667`, el resultado de validación `rechazada` y `comparada_con: 2`. Así se ve que se comparó con la versión 2 y no superó su recall.

**Si terminas antes:** vuelve a correr `python ciclo_fraude.py`. ¿Cuántas versiones hay ahora, y cuál está en producción? ¿Es lo que esperabas?

Tras volver a ejecutar el ciclo hay 6 versiones. Sigue en producción la versión 2: la nueva versión 5 obtuvo el mismo recall (`0.661`), no uno estrictamente mayor, así que la regla no mueve el alias. Las versiones 4 y 6 tampoco lo mejoran.

## Ejercicio 3: el registro de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio que construiste la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: el modelo, en el registro

- `servicio/registrar_modelo.py`: entrena tu modelo final, guarda su métrica principal en la corrida y lo registra como una versión nueva de un modelo con el nombre de tu proyecto. Cada vez que lo corres crea una versión; ninguna reemplaza a otra.
- `servicio/promover.py`: pone el alias `produccion` en la versión que le pases.
- Al menos dos versiones registradas (por ejemplo, con dos valores de un hiperparámetro), y una de ellas con el alias `produccion`.

Corre los scripts desde `psets/proyecto/` como módulos (`python -m servicio.registrar_modelo`), para que encuentren `modelado/`.

### Entregable 2: el servicio sabe qué versión sirve

- El script que exportaba el modelo (Semana 12) ahora exporta la versión con el alias `produccion`, y guarda su número junto al modelo (por ejemplo, en `servicio/modelo_version.txt`). La imagen lleva los dos archivos adentro: el contenedor no necesita llegar al servidor de MLflow.
- `/salud` y cada predicción responden `version_modelo`.
- Una prueba en `servicio/test_api.py` que compruebe que la predicción incluye la versión, con un modelo de prueba y una versión inventada.

### Entregable 3: `docs/despliegue.md`

Agrega la sección **Versionado y registro**: cómo se llama tu modelo en el registro, qué versión está en producción y con qué métrica, con qué criterio se mueve el alias, y los pasos para volver a la versión anterior.

**¿Con qué criterio decides que una versión nueva de tu modelo pasa a producción? ¿Quién lo decide en tu proyecto, y dónde queda registrada la decisión?**

El modelo del proyecto se llama `pronostico-walmart`. Tras agregar las ventas por fecha, tienda y categoría y separar fechas de entrenamiento, validación y prueba, registré en MLflow la versión 1 (mediana: MAE de validación 786.4538, prueba 881.5363) y la versión 2 (Ridge: 280.5868 y 315.4819). El alias `produccion` apunta a la versión 2 porque tuvo el menor error de validación. La persona responsable del modelo y Operaciones/Inventario deben aprobar una promoción usando la misma unidad y un corte temporal comparable; la corrida guarda las métricas, la etiqueta documenta la decisión y el alias señala la versión activa.

**Si tu servicio corre en un contenedor sin acceso al servidor de MLflow, ¿cómo sabe qué versión está sirviendo?**

MLflow solo se consulta al exportar. El exportador empaqueta `modelo.joblib` junto a `modelo_version.txt`; la API lee ese número al arrancar y lo devuelve en `/salud`, cada predicción y su registro. El contenedor no necesita una conexión al servidor de MLflow.

## Antes de la próxima sesión

**Lectura:** ["Machine learning model monitoring: Best practices"](https://www.datadoghq.com/blog/ml-model-monitoring-in-production-best-practices/), Datadog.

Tu servicio responde en unos milisegundos, `/salud` dice que todo está bien, y cada tarifa dice qué versión la calculó. ¿Qué le pasa a un modelo que responde rápido pero cada vez peor? ¿Cómo te enterarías?

Puede seguir respondiendo rápido y con HTTP 200 mientras aumenta el error o aparecen sesgos y predicciones inadecuadas. Lo detectaría comparando predicciones con ventas reales cuando estén disponibles (MAE por semana y versión) y, mientras tanto, vigilando cambios en la distribución de entradas y pronósticos; estas señales tempranas no sustituyen la métrica con verdad.
