# Arquitectura de agentes y su evolución

Este archivo es la **historia** de la arquitectura: cada etapa se agrega, las anteriores no se borran. El detalle del proyecto actual está en [proyecto.md](proyecto.md) y los términos en el [glosario](glosario.md).

## 1. Dos tipos de agentes

| Tipo | Quién es | Para qué sirve | Dónde está |
|---|---|---|---|
| **Del producto** | El agente analista de Olist | Responde preguntas de negocio | `src/` |
| **De desarrollo** | *Subagentes* de Claude Code (asistentes a los que se les delega una tarea) | Ayudan a construir el proyecto | `.claude/agents/` |

El agente analista **no tiene subagentes**: es un solo modelo que usa *herramientas* (funciones de código que puede pedir). El *juez* de las evals es otro modelo que califica respuestas, no un subagente.

```mermaid
flowchart LR
    subgraph Desarrollo
        U["Pedido de commit y push"] --> C["Claude Code"] --> D["Subagente documentador"]
        D --> DOC["docs/ y presentación"]
    end
    subgraph Producto
        Q["Pregunta de negocio"] --> A["Agente analista"] --> R["Respuesta"]
        E["Evals y juez"] -.examinan.-> A
    end
    C -.modifica.-> A
```

## 2. Evolución del agente analista

### v1 (18/11/2026, commit `4b668eb`): el loop a mano

```mermaid
flowchart LR
    P["Pregunta"] --> M["Modelo"]
    M <--> T1["describir_esquema"]
    M <--> T2["ejecutar_sql"]
    M --> R["Respuesta"]
```

El modelo pide una herramienta, el código la ejecuta y le devuelve el resultado, hasta que responde.

### v2 (18/11/2026, commit `9c10201`): contexto y observabilidad

```mermaid
flowchart LR
    S["Prompt: esquema y reglas del negocio"] --> M["Modelo"]
    P["Pregunta"] --> M
    M <--> T["ejecutar_sql"]
    M --> V["validar_respuesta"] --> R["Respuesta"]
    V -.reintento.-> M
    M -.-> L["Trazas"]
```

`describir_esquema` desaparece porque el esquema pasa al prompt (las instrucciones fijas del modelo).

### v3 (21/11/2026, commit `2dbb862`): planificar antes de consultar

```mermaid
flowchart LR
    S["Prompt + perfil de datos"] --> M["Modelo"]
    P["Pregunta"] --> M
    M <--> PL["planificar"]
    M <--> SQL["ejecutar_sql, solo con plan"]
    M --> V["validar_respuesta"] --> R["Respuesta"]
```

El código verifica que las columnas del plan existan.

### v4 (21/11/2026, commit `3095402`): búsqueda en reseñas

```mermaid
flowchart LR
    P["Pregunta"] --> M["Modelo"]
    M <--> PL["planificar: elige estrategia"]
    M <--> SQL["ejecutar_sql"]
    M <--> B["buscar_resenas"]
    B <--> I["Índice de reseñas"]
    M --> V["validar_respuesta"] --> R["Respuesta"]
```

Aparecen la *búsqueda semántica* (por significado) y el *routing* (elegir qué herramienta usar).

### v4 con guardrails (4/12/2026, commit `38a0408`)

Mismas piezas, con más controles. Un *guardrail* es un límite al comportamiento del agente.

| Cambio | ¿Se cumple por código? |
|---|---|
| El SQL no puede leer archivos ni ejecutar varias sentencias | Sí |
| Reintento si la API rechaza un pedido mal armado | Sí |
| Mínimo de 8 resultados por búsqueda | Sí |
| Aclaración de qué significa el total de reseñas | No: es un texto que el modelo lee |
| Frases descriptivas y varias búsquedas por tema | No: son instrucciones del prompt |

El mínimo de resultados y la aclaración del total todavía no se midieron con las evals.

## 3. Subagentes de desarrollo

| Subagente | Desde | Tarea | Estado |
|---|---|---|---|
| Copia temporal de Claude Code (*fork*) | 4/12/2026 | Crear la primera documentación y la presentación | Uso único, terminado |
| `documentador` | 4/12/2026 | Actualizar `docs/` y la presentación antes de cada commit y push | Primera ejecución el 4/12/2026 |

La definición del `documentador` está en `.claude/agents/documentador.md`. Que se lo llame depende de una instrucción en `CLAUDE.md`, no de un mecanismo automático.

### Etapa del 4/12/2026: documentación antes de cada commit

No cambia el agente analista: cambia la forma de construirlo. Un *commit* es una foto de los cambios guardada en el historial; *push* es enviarla al *repositorio* publicado (en GitHub).

```mermaid
flowchart TD
    U["Pedido de commit y push"] --> C["Claude Code lee la instrucción de CLAUDE.md"]
    C --> D["Subagente documentador"]
    D --> L["Revisa los cambios y verifica cifras"]
    L --> DOC["Actualiza docs/ y la presentación"]
    DOC --> I["Informa qué actualizó"]
    I --> C2["Claude Code cuenta los cambios y hace commit y push"]
```

Los límites del `documentador` (modificar solo `docs/` y la presentación, no hacer commit) son instrucciones escritas, **no** *guardrails*: su definición no le restringe las herramientas por código.

## 4. Planeado (todavía no existe)

1. Verificación por código de las citas y de las cifras aproximadas.
2. Separar el agente en módulos (datos, herramientas, prompt, loop).
3. LangGraph (un *framework* para armar agentes) y MCP (un estándar para conectar herramientas).
4. Producción: costos, límites y publicación.
