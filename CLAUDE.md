# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Cómo trabajar en este repo

Es un proyecto de aprendizaje sobre arquitectura de agentes. Quien lo desarrolla está aprendiendo:

- Responder en español, muy claro, explicando cada término técnico la primera vez.
- Avanzar de a un paso: explicar el problema, mostrar el cambio, aplicarlo y comprobarlo.
- No hacer commit ni push sin que te lo pidan.

El código, los comentarios, los prompts y los casos de evaluación están en español.

## Al pedir commit y push

Un pedido de commit y push marca un cambio sustancial. En ese orden:

1. Lanzar el subagente `documentador` (pasándole el enlace de la presentación) y esperar a que termine.
2. Contar qué actualizó.
3. Hacer el commit y el push, incluyendo `docs/` en el mismo commit.

## Comandos

Todo se corre **desde la raíz del repo** (las rutas `data/` y `logs/` son relativas). En esta máquina el entorno virtual está en la carpeta superior (`../.venv`), no en `.venv` como dice el README.

```bash
source ../.venv/bin/activate
pip install -r requirements.txt

python src/agente_v4.py              # modo interactivo
python src/agente_v4.py --demo       # preguntas de prueba
python src/indexar_resenas.py        # crea data/indice/ (requisito de la v4; una sola vez)
python src/busqueda.py "el producto llegó roto" --categoria office_furniture --puntaje-max 2

python evals/run_evals.py --agente v4 --set rag          # sets: desarrollo, validacion, test, rag
python evals/run_evals.py --agente v4 --casos c02,c10    # casos sueltos (del set indicado; por defecto desarrollo)
python evals/run_evals.py --agente v4 --set rag --repeticiones 3
```

- El valor por defecto de `--agente` es `v2`: indicarlo siempre.
- Agentes y evals llaman a la API de Groq (plan gratuito, con cuota diaria). `--sin-juez` ahorra llamadas.
- No hay tests unitarios, linter ni build. La verificación son las evals.
- Requiere `.env` con `GROQ_API_KEY` y los CSV de Olist (Kaggle) en `data/olist/`.

## Arquitectura

**Una versión por archivo.** `src/agente_v1.py` a `agente_v4.py` son copias sucesivas que registran la evolución; los cambios de cada una están marcados con etiquetas (`[V3-A]`, `[V4-B]`). La versión activa es la v4. Los arreglos van ahí, no en las anteriores.

**Contrato entre agentes y evals.** `evals/run_evals.py` importa `agente_<versión>` y usa `agente(pregunta)`, `client`, `con`, `FUNCIONES` y `MODEL`. Para medir sin modificar el agente, reemplaza `client.chat.completions.create` (cuenta tokens) y envuelve las herramientas de `FUNCIONES` (registra consultas y búsquedas). Se considera que una herramienta falló si su resultado empieza con `ERROR`. Cambiar esos nombres o ese prefijo rompe las evals.

**Flujo de la v4.** Loop de tool calling escrito a mano, con tres herramientas:

- `planificar`: obligatoria antes de las otras dos (se controla con `ESTADO`); verifica que las columnas declaradas existan y registra la estrategia (`sql`, `busqueda`, `sql+busqueda`, `no_se_puede`).
- `ejecutar_sql`: DuckDB en memoria, una sola sentencia SELECT. Los CSV se cargan como tablas y después se deshabilita el acceso a archivos; no volver a usar vistas ni reabrirlo.
- `buscar_resenas`: búsqueda semántica (`src/busqueda.py`) con filtros exactos y MMR. Devuelve ejemplos, nunca conteos.

El prompt de sistema se arma al importar el módulo, con el esquema y un perfil calculado desde los datos. Cada evento se agrega a `logs/trazas.jsonl`.

**Índice de reseñas.** `indexar_resenas.py` y `busqueda.py` tienen que usar el mismo modelo de embeddings (`multilingual-e5-small`, prefijos `passage:` y `query:`). La fila N de `metadata.parquet` corresponde al vector N de `embeddings.npy`.

## Reglas de las evals

- `desarrollo` sirve para iterar, `validacion` para elegir cambios y `test` es la medición final: **nunca** se modifica el agente para que apruebe casos de test.
- Una referencia o criterio de `test` solo se corrige si estaba mal o era ambiguo, y se anota en el registro de `evals/casos_test.yaml`.
- Un caso en el que el agente se rompe cuenta como fallado.
- La ejecución SQL es diagnóstica; la aprobación depende del juez, los valores en la respuesta y la ruta.
- `evals/resultados/` se versiona; `logs/` y `data/indice/` no.
