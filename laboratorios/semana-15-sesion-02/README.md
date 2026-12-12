# Semana 15, Sesión 2: Laboratorio Integrador II

> Objetivo: aplicar de forma integrada los temas de modelado, despliegue, monitoreo y comunicación del curso.

**Sin lectura nueva.**

## El caso

Dos hoteles en Portugal, uno de ciudad y uno de playa. Cada lunes, el área de ingresos decide qué habitaciones de las llegadas de esa semana vuelve a vender, apostando a que esas reservas se van a cancelar. Las dos formas de equivocarse no cuestan lo mismo:

| Error | Qué pasa | Costo |
|---|---|---|
| Se sobrevende y el huésped llega | Hay que alojarlo en otro hotel | 200 euros |
| No se sobrevende y la reserva se cancela | La habitación queda vacía | 100 euros |

Tu trabajo: un modelo que estime la probabilidad de cancelación de cada reserva, puesto a correr cada lunes, vigilado mes a mes y explicado al stakeholder del negocio.

## Los datos

[`starter/reservas_hotel.parquet`](./starter/reservas_hotel.parquet): 119 208 reservas con llegada entre el 1 de julio de 2015 y el 31 de agosto de 2017, de [Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Kaggle). Las publicaron Nuno Antonio, Ana de Almeida y Luís Nunes en [*Data in Brief*, 22 (2019), 41-49](https://doi.org/10.1016/j.dib.2018.11.126), con licencia CC BY 4.0. La descripción de cada columna está en la página de Kaggle; el objetivo es `is_canceled`.

El archivo ya está limpio: la fecha de llegada viene armada en `arrival_date`, el texto `"NULL"` de `country`, `agent` y `company` es un nulo, y se quitaron 180 reservas sin huéspedes y 2 con una tarifa imposible. Las filas idénticas se conservan: el dataset no trae identificador (`id_reserva` es el número de fila del original), y los autores dicen que cada fila es una reserva.

## Cómo se trabaja

Todo corre desde la carpeta `starter/`, con MLflow en el puerto 5050:

```
cd laboratorios/semana-15-sesion-02/starter
```

Son seis etapas. En cada una completas los `TODO` del archivo que dice la tabla, corres el script y después `python comprobar.py`. Pasas a la siguiente etapa cuando la tuya dice `OK`: cada script lee lo que dejó el anterior. Los scripts corren sin resolver; la salida de la primera corrida es parte del laboratorio.

| Etapa | Integra | Archivos | `TODO` |
|---|---|---|---|
| 1. El warehouse | Semanas 5 y 11 | `cargar.py` | 1 y 2 |
| 2. Entrenar y elegir | Semanas 9 a 11 | `entrenar.py`, `hotel.py` | 3 a 5 |
| 3. Registrar | Semanas 11 y 13 | `registrar.py` | 6 y 7 |
| 4. Puntuar la semana | Semana 12 | `puntuar_semana.py`, `test_puntuar_semana.py` | 8 a 10 |
| 5. Monitorear y decidir | Semanas 13 a 15 | `monitorear.py` | 11, y dos pasos sin `TODO` |
| 6. Comunicar | Semana 14 | este README | |

`hotel.py` es lo que comparten todas las etapas: las columnas del modelo, la preparación, los costos y `leer(periodo)`, que trae un período desde DuckDB.

## Etapa 1: el warehouse

`cargar.py` crea `hotel.duckdb` con la tabla `reservas` y la vista `reservas_modelo`, que agrega el período de cada reserva: entrenamiento hasta 2016, validación de enero a abril de 2017 y producción de mayo a agosto de 2017. El período de producción hace de "el futuro": el modelo no lo ve hasta la Etapa 5.

```
python cargar.py
```

- [x] Corrí `cargar.py` sin resolver y leí el período provisional.
- [x] TODO 1: el período sale de `arrival_date`.
- [x] TODO 2: el resumen por período muestra reservas, tasa de cancelación y fechas.
- [x] `comprobar.py` dice `Etapa 1: OK`.

**Respuesta 1 (TODO 1 y 2):** con el período provisional, ¿desde qué fecha empezaba la validación? Si el modelo se usa por primera vez en enero de 2017, ¿qué sabría al entrenar que ese día todavía no existe?

Con el reparto provisional, la validación empezaba el 1 de julio de 2015 y el entrenamiento incluía llegadas hasta el 30 de abril de 2017. Si el modelo se estrenara en enero de 2017, habría aprendido resultados de reservas con llegada posterior a ese día. Eso es información del futuro. Con el reparto corregido, el entrenamiento termina el 31 de diciembre de 2016 y la validación va del 1 de enero al 30 de abril de 2017.

## Etapa 2: entrenar y elegir

`entrenar.py` entrena una regresión logística (la línea base) y un bosque aleatorio, elige el umbral de cada uno por costo en validación y deja las dos corridas en el experimento `cancelaciones-hotel` de MLflow.

```
python entrenar.py
```

- [x] TODO 3: `mejor_umbral` devuelve el umbral de menor costo.
- [x] TODO 4: cada corrida guarda sus métricas y el pipeline como artefacto `modelo`.
- [x] Corrí `entrenar.py` y leí el costo de los dos modelos.
- [x] TODO 5 (`hotel.py`): quité la columna que no se conoce al puntuar, y volví a correr `entrenar.py`.
- [x] `comprobar.py` dice `Etapa 2: OK`.

**Respuesta 2 (antes del TODO 5):** costo 0 y recall 1.0 en los dos modelos. ¿Qué columna lo explica? ¿Qué día se conoce su valor?

La columna es reservation_status. Su valor final indica si la reserva terminó cancelada, como ausencia del huésped o con salida registrada, y por eso revela la respuesta que el modelo intenta predecir. Se conoce cuando ocurre ese estado final, en la fecha indicada por reservation_status_date para cada reserva; no estaba disponible al tomar la decisión del lunes. Por eso ambos modelos alcanzaban costo 0 y recall 1.0 antes de quitarla.

**Respuesta 3 (después del TODO 5):** ¿qué modelo gana, con qué umbral y qué costo? ¿Cuánto ahorra, en euros y en porcentaje, frente a no sobrevender nunca?

Gana el bosque aleatorio con umbral 0.50 y costo de validación de 421 900 euros. La regresión logística cuesta 444 600 euros. No sobrevender ninguna habitación costaría 673 600 euros, así que el bosque ahorra 251 700 euros, un 37.37 % respecto de esa referencia, según los costos de error fijados para el ejercicio.

## Etapa 3: registrar

`registrar.py` toma la corrida más barata de la última ejecución de `entrenar.py`, la registra como una versión nueva de `cancelaciones-hotel` con su umbral como etiqueta y le pone el alias `produccion`.

```
python registrar.py
```

- [x] TODO 6: las corridas quedan ordenadas por `metrics.costo_validacion`.
- [x] TODO 7: la versión nueva tiene el alias `produccion`.
- [x] Vi la versión, su etiqueta `umbral` y su corrida en la pestaña **Models** de MLflow.
- [x] `comprobar.py` dice `Etapa 3: OK`.

**Respuesta 4:** en MLflow, el experimento tiene también las corridas con costo 0. ¿Por qué `registrar.py` no eligió una de ellas? Si alguien pregunta dentro de un mes con qué columnas se entrenó el modelo de `produccion`, ¿dónde lo ves?

Las corridas de costo 0 pertenecen a una ejecución anterior que todavía usaba reservation_status. El registro considera solo las corridas de la última ejecución y, entre ellas, elige la de menor costo de validación. En MLflow se puede abrir la versión con alias produccion, seguir su identificador de corrida y leer el parámetro columnas; el artefacto modelo de esa misma corrida conserva el pipeline entrenado.

## Etapa 4: puntuar la semana

`puntuar_semana.py` carga la versión `produccion` y su umbral desde el registro, trae de DuckDB las llegadas de la semana y escribe `semana_<lunes>.csv`, con la versión que puntuó cada reserva.

```
python puntuar_semana.py 2017-08-07
pytest -v
```

- [x] TODO 8: la consulta trae las llegadas del lunes al domingo.
- [x] TODO 9: `puntuar` devuelve las cinco columnas del docstring.
- [x] TODO 10: `test_sobrevender_sigue_al_umbral` tiene sus `assert`, y `pytest -v` pasa.
- [x] `comprobar.py` dice `Etapa 4: OK`.

**Respuesta 5:** ¿cuántas llegadas tiene la semana del 7 de agosto y cuántas se sobrevenden? Esta decisión se toma en lote, el lunes. ¿Qué tendría que pasar en el hotel para que hiciera falta puntuar cada reserva en línea, al momento de hacerla?

Del 7 al 13 de agosto de 2017 llegan 1089 reservas y el modelo marca 236 para sobrevender. Haría falta puntuar en línea si el hotel decidiera aceptar, rechazar o revender habitaciones en cuanto entra cada reserva y no pudiera esperar al lote del lunes. En ese caso necesitaría disponibilidad actualizada y una respuesta del modelo durante la transacción.

**Respuesta 6 (TODO 10):** antes de escribir los `assert`, ¿qué decía `pytest` de `test_sobrevender_sigue_al_umbral`? ¿Por qué eso no prueba nada?

Pytest decía que las tres pruebas pasaban, incluida test_sobrevender_sigue_al_umbral. Esa prueba solo llamaba a la función: no tenía ninguna afirmación que comparara las decisiones con los resultados esperados. Podía pasar aunque ambos umbrales produjeran la misma decisión. Ahora comprueba que con 0.3 se sobrevenden las tres reservas de prueba y con 0.4 ninguna.

## Etapa 5: monitorear y decidir

`monitorear.py` puntúa las reservas de mayo a agosto de 2017 con la versión `produccion` y arma, mes por mes, el recall, el costo con y sin modelo, el PSI de `lead_time` contra el entrenamiento y una decisión. Después, la tasa de reubicación de los huéspedes de Portugal y del resto. El criterio está en las constantes del principio del archivo.

```
python monitorear.py
```

- [x] TODO 11: `psi`, la misma función de la Semana 14, Sesión 1.
- [x] `con_decision`, sin `TODO`: sigue el docstring.
- [x] `reubicados_por_grupo`, sin `TODO`: sigue el docstring.
- [x] `comprobar.py` dice `Etapa 5: OK`.

**Respuesta 7:** ¿qué meses dicen `ajustar`, y por cuál de las dos condiciones cada uno? ¿Algún mes dice `retirar`? ¿Qué significa eso en euros?

Julio dice ajustar por las dos condiciones: su PSI de lead_time es 0.308, superior a 0.25, y su recall de 0.473 cae por debajo de 0.85 veces el recall de validación, es decir, 0.49351. Agosto dice ajustar por el recall de 0.436; su PSI es 0.227 y no supera el umbral. Ningún mes dice retirar porque en los cuatro meses el costo con modelo es menor que sin modelo. Entre mayo y agosto, los costos estimados suman 625 700 euros con modelo frente a 899 800 euros sin él: una diferencia de 274 100 euros. En julio y agosto la diferencia es de 30 600 y 34 200 euros, respectivamente.

**Respuesta 8:** el PSI compara cada mes contra todo el entrenamiento, que incluye eneros y febreros. ¿El PSI de julio mide deriva, o mide el verano? ¿Contra qué referencia compararías julio de 2017?

El PSI de julio frente a todo el entrenamiento es 0.308, pero baja a 0.0757 al compararlo con los julios de 2015 y 2016 usando los mismos intervalos de lead_time. Buena parte de la alerta parece estacional, aunque ese contraste no descarta otros cambios y el recall de julio sí bajó. Compararía julio de 2017 con los julios históricos, especialmente el de 2016, y revisaría que la mezcla de los dos hoteles sea comparable.

**Respuesta 9:** ¿qué meses salen para revisar? De cada 100 huéspedes de Portugal que llegaron en julio, ¿a cuántos se reubicó? ¿Y del resto? `country` es una columna del modelo: ¿la dejarías? ¿Qué necesitas saber para decidirlo, y quién decide?

Julio y agosto salen para revisar. En julio se reubicó a 12.8 de cada 100 huéspedes de Portugal que llegaron, frente a 8.8 de cada 100 del resto. Mantendría country solo de forma provisional mientras se revisan esas decisiones; no aprobaría su uso automático futuro basándome únicamente en el ahorro total. Hace falta comparar el costo, la calibración y las reubicaciones por grupo con y sin esa columna, verificar cuándo se conoce el país y escuchar los reclamos de los huéspedes afectados. La gerencia de ingresos y operaciones debe decidir con el equipo de datos y atención al cliente; una brecha observada por sí sola no demuestra su causa.

## Etapa 6: comunicar

Con los números de `monitoreo.csv` y `reubicados.csv`, escribe lo que le dirías el 1 de septiembre de 2017 a la gerencia del hotel, que decide si el modelo sigue.

**El título (la conclusión, en una oración):**

Mantendría el bosque de forma provisional, con un ajuste del monitoreo y revisión humana de la sobreventa que afecta a huéspedes de Portugal.

**El número que la sostiene, en euros, con su supuesto:**

En las llegadas de mayo a agosto, el costo calculado fue 625 700 euros con el bosque y 899 800 euros sin sobrevender, un ahorro estimado de 274 100 euros. Ese cálculo supone 200 euros por cada huésped que llega a una reserva sobrevendida y 100 euros por cada cancelación que no se revendió; no incorpora precios, capacidad real ni otros costos de operación. La revisión humana propuesta podría cambiar ese ahorro.

**La limitación que tienen que conocer:**

Es una simulación retrospectiva con reservas agrupadas por fecha de llegada, no una fotografía de las reservas activas cada lunes. Por eso el ahorro no equivale a dinero observado en el hotel. Además, el PSI global mezcla estacionalidad con cambios reales y la tasa de reubicación de Portugal fue mayor que la del resto en julio y agosto.

**El pedido (qué decisión necesitas de ellos):**

Pido autorizar la continuidad provisional con revisión humana de las decisiones de sobreventa para Portugal, comparar el modelo con una versión sin country y recalibrar el PSI con meses comparables. Con esos resultados, la gerencia debe aprobar el ajuste o suspender la sobreventa automática para ese grupo antes del siguiente lote.

## Checklist final

- [x] `python comprobar.py` dice `OK` en las cinco etapas.
- [x] `pytest -v` pasa.
- [x] Las nueve respuestas y la Etapa 6 están escritas, con sus números.
- [x] Hiciste commit y push de `starter/` y de este README a tu fork (`hotel.duckdb` y el registro de MLflow no se suben).

**Si terminas antes:** agrega `assigned_room_type` a `CATEGORICAS`, vuelve a correr `entrenar.py` y compara el costo. ¿Cuándo se conoce el tipo de habitación asignada? ¿La usarías para puntuar la semana?

Al repetir el mismo entrenamiento y la selección de umbral incluyendo assigned_room_type, el bosque bajó su costo de validación de 421 900 a 419 200 euros, una mejora de 2700 euros, o 0.64 %. El tipo de habitación asignada puede cambiar por decisiones operativas o por una petición del huésped y el archivo contiene su valor final, sin garantizar que ya se conociera el lunes. No lo usaría para puntuar esa semana hasta contar con una fotografía de la asignación disponible antes de cada decisión.
