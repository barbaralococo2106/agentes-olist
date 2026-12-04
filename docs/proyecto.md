# Documentación del proyecto: agente analista sobre Olist

Estado al 4 de diciembre de 2026 (commit `38a0408`). Después de ese *commit* solo cambiaron la documentación y la forma de trabajo (ver el punto 9); el código y las evals son los mismos. Las palabras en *cursiva* están en el [glosario](glosario.md).
Para instalar y correr el proyecto, ver el [README](../README.md).

## 1. Qué es

Un proyecto para aprender a construir un *agente*: un programa en el que un modelo de lenguaje decide qué *herramientas* usar para responder. Responde preguntas de negocio sobre Olist, un e-commerce brasileño (datos públicos de Kaggle, unas 100.000 órdenes de 2016 a 2018).

Puede hacer dos cosas:
- **Medir**: escribe consultas *SQL* y las ejecuta sobre los datos.
- **Leer opiniones**: busca por significado en 40.668 reseñas con texto, escritas en portugués.

## 2. Arquitectura de la v4

```mermaid
flowchart TD
    P[Pregunta] --> M[Modelo gpt-oss-120b en Groq]
    M -->|pide una herramienta| H{Herramientas}
    H --> PL[planificar]
    H --> SQL[ejecutar_sql]
    H --> B[buscar_resenas]
    SQL --> DB[(DuckDB en memoria)]
    CSV[CSV de Olist] --> DB
    B --> IDX[(Índice: vectores y metadata)]
    CSV --> IX[indexar_resenas.py] --> IDX
    PL --> M
    DB --> M
    IDX --> M
    M -->|respuesta final| V[validar_respuesta]
    V -->|formato roto: un reintento| M
    V --> R[Respuesta]
    M -.-> T[logs/trazas.jsonl]
```

El diagrama muestra el agente del producto. Para trabajar en el proyecto se usa además un *subagente* de desarrollo, `documentador`, que actualiza `docs/` y la presentación antes de cada *commit* y *push*; no forma parte del agente analista (ver [arquitectura.md](arquitectura.md)).

El corazón es el *loop*: el modelo pide una herramienta, el código la ejecuta, le devuelve el resultado y se repite, hasta 10 pasos. El modelo nunca ejecuta nada por su cuenta.

| Archivo | Qué hace |
|---|---|
| `src/agente_v4.py` | El agente actual: prompt, herramientas y loop |
| `src/indexar_resenas.py` | Convierte cada reseña en un *embedding* y guarda el índice |
| `src/busqueda.py` | Filtra, busca por similitud y diversifica los resultados |
| `evals/run_evals.py` | Examina al agente y calcula los puntajes |
| `evals/casos*.yaml` | Las preguntas de examen y sus referencias |

## 3. Evolución

La historia con diagramas por versión y los subagentes está en [arquitectura.md](arquitectura.md).

| Versión | Qué agrega | Por qué |
|---|---|---|
| v1 | Loop escrito a mano, SQL | Entender cómo funciona un agente sin *frameworks* |
| v2 | Esquema y reglas del negocio en el prompt, *trazas*, validación de la respuesta, temperature=0 | Corregir errores vistos en la v1 y poder investigar qué pasó |
| v3 | Perfil de datos automático, buenas prácticas, herramienta `planificar` verificada por código | El agente no sabía que 2018 está incompleto y usó una columna que no existe |
| v4 | Búsqueda en reseñas (*RAG*) y elección de estrategia (*routing*) | Responder qué dicen los clientes, no solo cuánto |

Cada versión es un archivo aparte: queda el registro de la evolución, a cambio de código repetido.

## 4. Cómo se evalúa

Una *eval* es un examen automático. Hay cuatro conjuntos de preguntas:

| Conjunto | Casos | Para qué |
|---|---|---|
| desarrollo | 13 | Iterar |
| validación | 12 | Elegir cambios |
| test | 10 | Medición final; no se usa para corregir el agente |
| rag | 8 | Preguntas sobre el texto de las reseñas |

Y cuatro mediciones:
- **Ejecución:** si alguna consulta SQL coincide con la de referencia. Es diagnóstica: no decide la aprobación.
- **Valores:** si las cifras clave aparecen en la respuesta.
- **Juez:** otro modelo (gpt-oss-20b) la califica como correcta, parcial o incorrecta.
- **Ruta:** si usó las herramientas y filtros esperados.

Un caso en el que el agente se rompe cuenta como fallado. Si falla el juez (`error_juez`), el caso también suma 0 en su puntaje, aunque la culpa no sea del agente.

## 5. Resultados

### SQL

| Medición (juez) | Resultado |
|---|---|
| Desarrollo, primera comparación: v1 | 10 de 13 correctas |
| Desarrollo, primera comparación: v2 | 13 de 13 correctas |
| Validación: v2 | 9 de 12 correctas |
| Test: v2 | 70% |
| Test: v3 | 95% |

Cómo leer las dos cifras de test:
- Combinan la corrida completa de 10 preguntas con una segunda corrida de t02 y t04, hecha después de corregir esas referencias. La primera corrida sola de la v3 dio 90%.
- En la v2, el 70% incluye un caso (t05) en el que falló el juez y que cuenta como 0.
- Son 10 preguntas: cada una vale 10 puntos. Es una señal, no una medida precisa.
- En la corrida completa, la v3 usó unas 2,4 veces más *tokens* que la v2.

### RAG (v4)

| Corrida | Casos | Resultado del juez |
|---|---|---|
| 21/11 | 8 | 2 correctas, 2 parciales, 2 incorrectas, 2 rotas: **37,5%** (el script de entonces mostraba 50%) |
| 4/12, tras el reintento | r06, r07 | r06 parcial, r07 correcta |
| 4/12, tras cambiar las instrucciones de búsqueda | r01, r02, r04, r06 | r02, r04 y r06 correctas; en r01 falló el juez |

Las corridas del 4/12 son parciales y de una sola vez: **no permiten afirmar cuánto mejoró**. Además, al leerlas a mano, r01 tenía afirmaciones inventadas y r06 había concluido a partir de una sola búsqueda.

La v4 se corrió sobre 3 de las 10 preguntas de test (las 3 correctas), antes de los cambios del 4/12.

**Sin medir:** el mínimo de 8 resultados y la aclaración sobre el total.

## 6. Decisiones y por qué

| Decisión | Motivo |
|---|---|
| Loop a mano antes de usar un framework | Entender qué automatiza un framework |
| Esquema y reglas dentro del prompt | El modelo no adivina cómo se cruzan las tablas |
| DuckDB | Permite usar SQL sobre archivos CSV sin instalar un servidor |
| Una reseña = un documento, sin *chunking* | Son textos muy cortos |
| Modelo de embeddings multilingüe y local | Reseñas en portugués, preguntas en español, sin costo de API |
| numpy en vez de una base vectorial | El volumen entra en memoria |
| Filtrar antes de buscar | Los resultados siempre cumplen el filtro |
| Diversidad (*MMR*) | Evitar resultados casi idénticos |
| Juez distinto del agente | Que no se califique a sí mismo |

## 7. Guardrails

Un *guardrail* es un límite que se cumple en el código, decida lo que decida el modelo.

| Guardrail | Qué evita |
|---|---|
| `planificar` obligatorio y con columnas verificadas | Consultar columnas inexistentes |
| Una sola sentencia SELECT | Borrar o modificar datos |
| Datos en memoria y acceso a archivos deshabilitado | Leer archivos de la computadora (por ejemplo, el de las claves) |
| Máximo de pasos y de reintentos | Loops sin fin |
| `validar_respuesta` | Respuestas vacías o con formato roto |
| Cada búsqueda pide entre 8 y 15 resultados (llegan menos si los filtros dejan menos reseñas) | Concluir con muy pocas reseñas |

Los dos de seguridad del SQL están **solo en la v4**; las versiones anteriores siguen sin ellos.

Las reglas escritas en el prompt (por ejemplo, "no inventes citas") **no** son guardrails: el modelo puede no cumplirlas.

## 8. Problemas encontrados

| Problema | Solución | Estado |
|---|---|---|
| Dos reglas pegadas en `.gitignore`: el índice y las trazas iban a subirse | Se separaron antes del commit | Resuelto |
| Un SELECT podía leer archivos locales | Guardrails del punto 7 | Resuelto en la v4 |
| Un caso roto salía del promedio del juez | Cuenta como fallado | Resuelto |
| Un pedido de herramienta mal armado cortaba el programa | Reintento, hasta 2 veces | Resuelto |
| Búsquedas con palabras sueltas u `OR` | Instrucciones de búsqueda descriptiva y por temas | Se cumple a veces |
| "Reseña con comentario" era ambiguo | Se definió: la que tiene mensaje | Resuelto |
| El total de reseñas filtradas se leyó como "reseñas sobre el tema" | Aclaración en el mensaje de la herramienta | Sin medir |
| Citas y afirmaciones inventadas | Verificar citas por código | **Pendiente** |

## 9. Quién hizo qué

- **Ya estaba en el repo antes de la sesión del 4/12** (commits del 18 al 21 de noviembre): las versiones v1 a v4, la búsqueda, las evals y sus resultados.
- **Aplicado por Claude el 4/12, a pedido:** `.gitignore`, seguridad del SQL, conteo de casos rotos, reintento, instrucciones de búsqueda, definición de "comentario", `CLAUDE.md`, actualización del README y esta documentación.
- **Escrito por quien desarrolla el proyecto, con guía, el 4/12:** el mínimo de 8 resultados (con la descripción de `k`) y la aclaración sobre el total.

- **Agregado después del commit `38a0408`:** la instrucción de `CLAUDE.md` sobre qué hacer al pedir commit y push, el subagente `documentador` (`.claude/agents/documentador.md`) y el registro [arquitectura.md](arquitectura.md).

## 10. Pendientes

1. Corregir la puntuación del mensaje del total en `buscar_resenas` (falta un espacio después de "porcentajes." y el punto final).
2. Ejercicio 3a: escribir `citas_inventadas` (sin empezar). Después, 3b (guardar lo recuperado) y 3c (conectarlo al reintento y citar en portugués).
3. Verificar que las cifras aproximadas se presenten como aproximadas (caso r05).
4. Evaluar si exigir varias búsquedas en preguntas generales.
5. Avisar por código cuando un período está incompleto (caso t05).
6. Escribir preguntas RAG nuevas para la medición final; correr RAG con repeticiones y las 10 de test.
7. Separar el código en módulos.
8. LangGraph y servidor *MCP*.
9. Producción: costos, límites y despliegue.
