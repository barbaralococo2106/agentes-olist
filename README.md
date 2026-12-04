# Agente analista sobre Olist

Proyecto de aprendizaje: construir un agente con LLMs, de un loop escrito a mano a un sistema evaluado de forma rigurosa, sobre el dataset público de e-commerce de Olist (unas 100.000 órdenes, Brasil 2016-2018).

El agente responde preguntas de negocio en lenguaje natural ("¿qué categorías tienen peor review?") escribiendo y ejecutando SQL sobre los datos.

## Etapas

| Etapa | Qué se construyó | Estado |
|---|---|---|
| 1. Loop a mano | Agente con tool calling y SQL, sin frameworks (`src/agente_v1.py`) | ✅ |
| 2. Contexto y observabilidad | Esquema y reglas del dominio en el prompt, trazas JSONL, validación de la respuesta final (`src/agente_v2.py`) | ✅ |
| 4. Evals | Sets de desarrollo, validación y test; tres métricas; corridas repetidas (`evals/`) | ✅ |
| 4b. Generalización | Perfil de datos automático, buenas prácticas y planificación verificada por código (`src/agente_v3.py`) | ✅ |
| 3. RAG sobre reseñas | Búsqueda semántica en el texto de las reseñas y routing entre SQL y texto (`src/agente_v4.py`) | 🔧 En ajuste |
| 5. Frameworks y MCP | LangGraph y servidor MCP | ⏳ |
| 6. Producción | Costos, guardrails y deploy | ⏳ |

## Resultados

Medición final en el **set de test**: 10 preguntas que no se usaron para diseñar ninguna versión.

| | v2 | v3 |
|---|---|---|
| Respuestas correctas (juez) | 70% | **95%** |
| Tokens (relativo) | 1× | ~2,4× |

Qué explica la mejora de la v3:
- **Perfil de datos automático:** el agente sabe qué períodos tienen cobertura incompleta (los datos terminan en octubre de 2018).
- **Planificación verificada por código:** antes de consultar, el agente declara qué columnas necesita y el código verifica que existan. Así dejó de inventar métricas sin datos (por ejemplo, un "margen" sin columnas de costo).

### Cómo se evalúa

- **Tres sets:** desarrollo (para iterar), validación (para elegir cambios) y test (medición final, nunca se usa para corregir). Es el mismo esquema train / validation / test de ML.
- **Tres métricas:** coincidencia del SQL con una referencia verificada (diagnóstica), cifras clave presentes en la respuesta y un LLM como juez (otro modelo, para evitar que se autoevalúe con benevolencia).
- **Revisión manual de las fallas:** en la primera corrida de la v3 sobre test, 3 de las 4 fallas eran errores de la eval, no del agente (referencias sobreespecificadas, criterios ambiguos para el juez). Las correcciones están registradas en `evals/casos_test.yaml`.

### Limitaciones conocidas

- **t05:** al reportar el total de un año incompleto (2018), el agente no siempre advierte que el período está incompleto, aunque la información está en su contexto. El arreglo previsto es verificarlo con código en la herramienta de planificación, en una v4 que se medirá con un set de test nuevo.
- **Costo:** la v3 usa unas 2,4 veces más tokens que la v2 y tiene más latencia.

## Estado de la v4 (RAG)

Hecho:
- **Seguridad:** el SQL del modelo ya no puede leer archivos ni ejecutar más de una sentencia.
- **Robustez:** si la API rechaza un pedido de herramienta mal armado, el agente reintenta en vez de cortarse.
- **Medición:** un caso en el que el agente se rompe ahora cuenta como fallado. Con esa regla, la primera corrida del set RAG (8 casos) da 37,5% según el juez, no 50%.
- **Búsqueda:** instrucciones para usar frases descriptivas y varias búsquedas por tema, mínimo de 8 resultados y aclaración de qué significa el total.

Observado al revisar a mano (corridas parciales de pocos casos):
- El agente a veces inventa citas o afirmaciones que no están en las reseñas recuperadas, y el juez no siempre lo detecta.
- No siempre hace varias búsquedas, así que puede concluir solo sobre el tema que buscó.

Pendiente:
- Verificar por código que cada cita exista en lo recuperado.
- Verificar que las cifras aproximadas se presenten como aproximadas (r05).
- Escribir preguntas RAG nuevas para la medición final, y correr el set RAG con repeticiones y las 10 preguntas de test. El mínimo de resultados y la aclaración del total todavía no se midieron.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # completar GROQ_API_KEY
```

Datos: descargar "Brazilian E-Commerce Public Dataset by Olist" de Kaggle y descomprimir los CSV en `data/olist/`.

## Uso

```bash
python src/indexar_resenas.py                         # una sola vez: índice para la v4
python src/agente_v4.py                               # modo interactivo
python evals/run_evals.py --agente v4 --set rag       # evaluar RAG
python evals/run_evals.py --agente v3 --set test      # medición de la tabla de resultados
```

Stack: Python, DuckDB, SDK de OpenAI apuntando a Groq (plan gratuito), modelo gpt-oss-120b (juez: gpt-oss-20b).
