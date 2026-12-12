# Semana 13, Sesión 2: Monitoreo en producción I: métricas de rendimiento

> Objetivo de la sesión: definir las métricas de monitoreo del modelo de tu proyecto en producción, distinguiendo métricas de sistema (latencia, disponibilidad) de métricas de modelo (desempeño).

**Lectura previa de esta sesión:** ["Machine learning model monitoring: Best practices"](https://www.datadoghq.com/blog/ml-model-monitoring-in-production-best-practices/), Datadog.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 8: Data Distribution Shifts and Monitoring.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los laboratorios de hoy son scripts. El Ejercicio 1 no necesita levantar uvicorn: `simular_noviembre.py` le manda las peticiones al servicio con `TestClient`, como las pruebas.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿por qué no alcanza con vigilar la salud y el volumen de peticiones del servicio? ¿Qué hay que medir además?**

La salud y el volumen solo muestran si el sistema responde; no dicen si el modelo sigue acertando. Además de latencia, disponibilidad y errores, hay que medir el desempeño contra la verdad cuando llegue, y observar cambios en los datos de entrada y en la distribución de predicciones para detectar regresiones o drift.

**El artículo dice que la verdad (ground truth) a veces llega con demora, o no llega. ¿Qué propone medir mientras tanto?**

Mientras se esperan las etiquetas, se pueden vigilar métricas proxy: drift en las features y en las predicciones, calidad y faltantes de datos, y métricas de confianza o del comportamiento del modelo. Alertan sobre cambios posibles, pero no prueban por sí solas que las predicciones sean incorrectas.

## Pregunta de apertura

Tu servicio responde en unos milisegundos, `/salud` dice que todo está bien, y cada tarifa dice qué versión la calculó. ¿Qué le pasa a un modelo que responde rápido pero cada vez peor? ¿Cómo te enterarías?

Un servicio sano puede producir errores sistemáticos aunque responda rápido. Registraría las predicciones y su versión, y calcularía MAE cuando se conozca la tarifa cobrada; mientras tanto, vigilaría los datos de entrada y la distribución de predicciones para buscar señales tempranas.

## Ejercicio 1: la tarifa, instrumentada

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). Es el servicio de la tarifa con la versión 1 del modelo (la red de 64 neuronas), ahora con dos agregados. Un middleware (una función que corre alrededor de cada petición) mide cuánto tarda cada predicción y con qué código responde; `/metricas` resume esas mediciones. Y cada predicción queda guardada en `predicciones.jsonl`, con un identificador que la app guarda junto al viaje. [`simular_noviembre.py`](./starter/ejercicio1/simular_noviembre.py) manda al servicio los 1156 viajes de noviembre y escribe `cobros.csv`, lo que el sistema de cobros anotó al terminar cada viaje: el identificador de la predicción y la tarifa cobrada (no lo modifiques). [`desempeno.py`](./starter/ejercicio1/desempeno.py) une las dos cosas y calcula el error por semana. Los 4 `TODO`: medir la latencia, resumir las métricas, guardar cada predicción y calcular el error por semana.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python entrenar.py
python simular_noviembre.py
python desempeno.py
pytest -v
```

**Respuesta 1 (antes de los TODO):** los 1156 viajes recibieron su tarifa. ¿Qué dicen `/metricas` y `desempeno.py`? ¿Qué podrías afirmar sobre el servicio en noviembre?

La simulación registró 1159 peticiones contando tres entradas mal formadas: p95 de `12.86 ms`, tres errores 422 y ningún error de servidor. Antes de completar el TODO 4, `desempeno.py` no producía el desglose semanal del MAE; las respuestas exitosas y un `/salud` correcto no bastaban para afirmar que el modelo mantenía su calidad. Tras completar el cálculo, se ve que el error aumenta desde la semana del 16.

**Respuesta 2 (TODO 1 y 2):** antes de correr la simulación, ¿qué latencia p95 esperas, y cuántos errores de validación? ¿Esperas que la latencia cambie entre la primera y la última semana del mes?

Esperaba una p95 del orden de milisegundos y cero errores 422 para las peticiones válidas. La simulación añade tres peticiones mal formadas a propósito, así que al final cuenta tres errores de validación. No esperaba una tendencia semanal de latencia por el mero paso del tiempo, aunque el volumen y la máquina pueden mover el percentil.

**Respuesta 3 (TODO 3):** el servicio devuelve `id_prediccion` y lo guarda en el registro. ¿Para qué lo necesita el sistema de cobros? ¿Qué pasaría si solo se guardaran la fecha y la tarifa estimada?

El sistema de cobros necesita el identificador para asociar la tarifa realmente cobrada con la predicción exacta que originó el viaje, y así calcular error y auditar la versión. Fecha y tarifa no bastan: varios viajes pueden compartir fecha y monto, lo que vuelve ambigua la unión.

**Respuesta 4 (TODO 4):** el MAE en prueba de la versión 1 fue 1.17. Antes de correr `desempeno.py`, ¿qué esperas para cada semana de noviembre?

Si el comportamiento no cambió, esperaría un MAE semanal cercano al MAE de prueba `1.17`, con variación por el tamaño y composición de cada semana. No se puede asumir que será idéntico: el resultado medido puede revelar un cambio en el entorno.

**Lo que mostró el monitoreo:**

Latencia p95: `12.86 ms`; errores de validación: `3`; errores de servidor: `0`.

| Semana que empieza | Viajes | MAE | Veces la referencia 1.17 |
|---|---:|---:|---:|
| 2026-11-02 | 291 | 1.1792 | 1.01 |
| 2026-11-09 | 318 | 1.3403 | 1.15 |
| 2026-11-16 | 308 | 4.2916 | 3.67 |
| 2026-11-23 | 239 | 4.3042 | 3.68 |

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el fraude, cuando la verdad tarda tres semanas

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de fraude guardó los 5874 pagos que evaluó en noviembre en [`predicciones_fraude.csv`](./starter/ejercicio2/predicciones_fraude.csv): la probabilidad, si mandó el pago a revisión y cuánto tardó. Un fraude se confirma cuando el titular de la tarjeta reclama el cobro, entre 2 y 21 días después; los confirmados están en [`contracargos.csv`](./starter/ejercicio2/contracargos.csv). Hoy es 14 de diciembre. [`monitoreo_fraude.py`](./starter/ejercicio2/monitoreo_fraude.py) arma el reporte del mes. Los pasos 1 a 3 tienen `TODO`: la latencia p95 por día, la tasa de alertas por semana y los fraudes confirmados hasta hoy. Los pasos 4 (el recall de las semanas cuyos fraudes ya se confirmaron) y 5 (las alertas) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python monitoreo_fraude.py`.

**Respuesta 1:** el reporte da tres tipos de alerta. ¿Cuáles son de sistema y cuáles de modelo? ¿El día de la latencia alta coincide con alguna semana de recall bajo?

La alerta de sistema fue la latencia p95 de `78.2 ms` el 10 de noviembre. Las alertas del modelo fueron la caída de la tasa de revisión en las semanas del 16 (`0.0503`) y del 23 (`0.0456`), más el recall bajo (`0.276`) para la semana del 16. El 10 pertenece a la semana del 9, no coincide con la semana de recall bajo.

**Respuesta 2:** la tasa de alertas se puede calcular el mismo día; el recall, tres semanas después. ¿Qué semana mostró primero el problema la tasa de alertas, y cuándo lo confirmó el recall? ¿Por qué la tasa de alertas no alcanza para decir que el modelo empeoró?

La tasa de alertas señaló primero la semana del 16 de noviembre (`0.0503`), que ya se conoce esa semana; también cayó a `0.0456` la semana del 23. El recall confirmó el problema de la semana del 16 el 14 de diciembre, cuando ya maduró el período de confirmación. La tasa de alertas mide cuántos pagos se revisan, no cuántos eran fraude: puede cambiar por el mix de entradas o la política sin que cambie el acierto.

**Respuesta 3:** ¿por qué el reporte no muestra el recall de la semana del 23 de noviembre, si ya hay fraudes confirmados de esa semana?

La semana del 23 termina el 29 de noviembre y su demora máxima de confirmación vence el 20 de diciembre. Al 14 de diciembre hay algunos contracargos, pero no se sabe todavía que todos los fraudes de esa semana hayan llegado; incluirla sesgaría el recall a la baja.

**Si terminas antes:** cambia `HOY` a `"2026-11-30"` y vuelve a correr. ¿Qué semanas tienen recall? ¿Desde qué día el reporte puede mostrar la caída del recall de la semana del 16?

Al 30 de noviembre solo está madura la semana del 2 de noviembre, con recall `0.767`. La semana del 16 termina el 22 de noviembre y alcanza su demora de 21 días el 13 de diciembre; desde ese día el reporte puede mostrar su recall.

## Ejercicio 3: el monitoreo de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio de las dos sesiones anteriores. Esta vez no hay plantilla.

### Entregable 1: el servicio, instrumentado

- Un middleware que mida la latencia y el código de cada predicción, y una ruta `/metricas` con, al menos, la cantidad de peticiones, los errores de validación, los errores de servidor y la latencia p50 y p95.
- Cada predicción queda en un registro (un archivo JSONL en `monitoreo/`, por ejemplo) con su identificador, el momento, la versión del modelo, la entrada y la salida. Lo que haga falta para unirla después con la verdad tiene que estar en ese registro.
- Pruebas en `servicio/test_api.py` que comprueben que una predicción queda registrada y que `/metricas` separa los errores de validación de los de servidor, con un registro temporal (`tmp_path`).

### Entregable 2: `monitoreo/desempeno.py`

Une el registro con la verdad de tu proyecto y calcula la métrica de la Semana 11 por período (día o semana) y por versión. Si en tu proyecto la verdad no llega, o llega muy tarde, define una métrica que se pueda calcular antes y explica qué te dice y qué no.

### Entregable 3: `docs/monitoreo.md`

Una tabla con cada métrica que vigilas: si es de sistema o de modelo, de dónde sale, cuándo se conoce y con qué umbral alerta.

**¿Cuánto tarda en llegar la verdad en tu proyecto, y qué métrica te avisa mientras tanto?**

No hay un plazo documentado para que `UNITS` se cierre en producción; por eso no doy una demora inventada. Para comprobar el código hice un backtest con 8 760 predicciones y ventas históricas agregadas, que produjo MAE por semana y versión; esto no representa tráfico de producción. Mientras llega la verdad, observo combinaciones nuevas, distribución de pronósticos cero/negativos y las métricas de sistema. Ninguna de esas señales demuestra si el pronóstico acertó.

**¿Qué falla de tu modelo no vería ninguna de tus métricas de sistema?**

Ninguna métrica de sistema detectaría un deterioro de exactitud o sesgo si la API sigue disponible, rápida y sin errores. Para verlo se necesita comparar las unidades pronosticadas con las ventas reales y seguir MAE por período y versión.

## Antes de la próxima sesión

**Lectura:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe el servicio son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

Cambió la relación entre las características del viaje y la tarifa real, aunque la distribución de viajes se mantuviera parecida: es un cambio de concepto. Mirar solo las entradas no bastaría para detectarlo; habría que observar la tarifa cobrada y comparar el error de las predicciones con esa verdad.

Cambió la relación entre las features y la tarifa real (concept drift), no necesariamente la distribución de las features. Mirar solo los viajes entrantes no lo habría detectado; hay que unir las predicciones con las tarifas cobradas y medir el error por semana y versión cuando llegue la verdad.
