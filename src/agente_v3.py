"""
Etapa 4b — Agente analista v3: perfil de datos, buenas prácticas y planificación.

Parte de agente_v2.py. Los cambios nuevos están marcados con [V3-A], [V3-B] y [V3-C]
y salen de los errores que mostró el set de VALIDACIÓN, resueltos de forma GENERAL
(ninguna regla menciona un caso puntual):

  [V3-A] Perfil de datos automático: filas por tabla, rango de fechas y meses con
         cobertura incompleta. Se calcula solo, sirve para cualquier dataset.
         (v01/v02: el agente no sabía que 2018 termina en octubre.)
  [V3-B] Buenas prácticas de análisis en el prompt: períodos con año, comparar
         períodos equivalentes, no inventar métricas si faltan datos.
  [V3-C] Herramienta "planificar": antes de consultar, el agente tiene que escribir
         cómo interpreta la pregunta y qué columnas necesita. El CÓDIGO verifica que
         esas columnas existan y bloquea el SQL hasta que haya un plan.
         (v10: el agente usó una columna "costo" que no existe.)

Uso:
    python src/agente_v3.py           # modo interactivo
    python src/agente_v3.py --demo    # corre las 3 preguntas de prueba
"""

import json
import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import duckdb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DATA_DIR = Path(os.getenv("OLIST_DIR", "data/olist"))
LOG_FILE = Path("logs/trazas.jsonl")
MODEL = os.getenv("MODEL", "openai/gpt-oss-120b")
MAX_PASOS = 10
MAX_REINTENTOS = 1      # cuántas veces le pedimos que rehaga una respuesta final rota
MAX_FILAS = 50
MAX_CHARS = 4000

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)


# ---------------------------------------------------------------------------
# Datos (igual que v1)
# ---------------------------------------------------------------------------
def cargar_base(data_dir: Path) -> duckdb.DuckDBPyConnection:
    csvs = sorted(data_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No encontré CSVs en {data_dir.resolve()}")
    con = duckdb.connect()
    for csv in csvs:
        nombre = csv.stem.replace("olist_", "").replace("_dataset", "")
        con.execute(
            f"CREATE VIEW {nombre} AS SELECT * FROM read_csv_auto('{csv.as_posix()}')"
        )
    return con


con = cargar_base(DATA_DIR)


# [V3-A] Perfil de datos: se calcula al arrancar, a partir de los datos mismos.
def perfil_de_datos() -> str:
    lineas = []
    for (tabla,) in con.execute(
        "SELECT table_name FROM information_schema.tables ORDER BY 1"
    ).fetchall():
        filas = con.execute(f"SELECT COUNT(*) FROM {tabla}").fetchone()[0]
        lineas.append(f"- {tabla}: {filas:,} filas")

    columnas_fecha = con.execute(
        """
        SELECT table_name, column_name FROM information_schema.columns
        WHERE data_type LIKE 'TIMESTAMP%' OR data_type = 'DATE'
        ORDER BY 1, 2
        """
    ).fetchall()
    for tabla, col in columnas_fecha:
        minimo, maximo = con.execute(f"SELECT MIN({col}), MAX({col}) FROM {tabla}").fetchone()
        # Meses con menos del 10% de los registros de un mes típico: cobertura incompleta.
        incompletos = [m for (m,) in con.execute(
            f"""
            WITH m AS (
                SELECT strftime({col}, '%Y-%m') AS mes, COUNT(*) AS n
                FROM {tabla} WHERE {col} IS NOT NULL GROUP BY 1
            )
            SELECT mes FROM m WHERE n < 0.1 * (SELECT median(n) FROM m) ORDER BY 1
            """
        ).fetchall()]
        linea = f"- {tabla}.{col}: desde {minimo:%Y-%m-%d} hasta {maximo:%Y-%m-%d}"
        if incompletos:
            linea += f"; meses con cobertura incompleta: {', '.join(incompletos)}"
        lineas.append(linea)
    return "\n".join(lineas)


# Columnas válidas, para que planificar() pueda verificar lo que pide el modelo.
COLUMNAS_VALIDAS = {
    f"{t}.{c}".lower() for t, c in con.execute(
        "SELECT table_name, column_name FROM information_schema.columns"
    ).fetchall()
}
COLUMNAS_SIN_TABLA = {c.split(".", 1)[1] for c in COLUMNAS_VALIDAS}


def esquema_como_texto() -> str:
    filas = con.execute(
        """
        SELECT table_name, column_name, data_type
        FROM information_schema.columns
        ORDER BY table_name, ordinal_position
        """
    ).fetchall()
    tablas: dict[str, list[str]] = {}
    for tabla, columna, tipo in filas:
        tablas.setdefault(tabla, []).append(f"{columna} ({tipo})")
    return "\n".join(f"- {t}: {', '.join(cols)}" for t, cols in tablas.items())


# ---------------------------------------------------------------------------
# Herramientas
# [V3-C] ESTADO guarda si ya hubo un plan en la pregunta actual (se reinicia en agente()).
# ---------------------------------------------------------------------------
ESTADO = {"plan_hecho": False}


def planificar(interpretacion: str, metrica: str, columnas_necesarias: list,
               se_puede_responder: bool, datos_faltantes: list | None = None) -> str:
    """[V3-C] El modelo declara su plan; el código lo verifica contra el esquema real."""
    inexistentes = [
        c for c in columnas_necesarias
        if c.lower() not in COLUMNAS_VALIDAS and c.lower() not in COLUMNAS_SIN_TABLA
    ]
    if inexistentes:
        return (f"ATENCIÓN: estas columnas NO existen en la base: {', '.join(inexistentes)}. "
                "Revisá el esquema. Si la pregunta necesita datos que no existen, "
                "volvé a planificar con se_puede_responder=false.")
    ESTADO["plan_hecho"] = True
    if not se_puede_responder:
        return ("Plan registrado: la pregunta NO se puede responder con estos datos. "
                "Respondé explicando qué dato falta. No calcules una métrica sustituta; "
                "como mucho, sugerí una alternativa para que el usuario decida.")
    return "Plan registrado. Ahora ejecutá las consultas necesarias."


def ejecutar_sql(query: str) -> str:
    if not ESTADO["plan_hecho"]:
        return "ERROR: antes de consultar tenés que llamar a la herramienta planificar."
    q = query.strip().lower()
    if not (q.startswith("select") or q.startswith("with")):
        return "ERROR: solo se permiten consultas SELECT/WITH."
    try:
        df = con.execute(query).fetchdf()
    except Exception as e:
        return f"ERROR al ejecutar SQL: {e}"
    texto = df.head(MAX_FILAS).to_string(index=False)
    if len(df) > MAX_FILAS:
        texto += f"\n... ({len(df)} filas en total, se muestran {MAX_FILAS})"
    return texto[:MAX_CHARS]


FUNCIONES = {"planificar": planificar, "ejecutar_sql": ejecutar_sql}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "planificar",
            "description": "Llamala SIEMPRE antes de cualquier consulta. Declarás cómo "
                           "interpretás la pregunta, qué métrica vas a calcular y qué "
                           "columnas necesitás (formato tabla.columna). El sistema verifica "
                           "que las columnas existan.",
            "parameters": {
                "type": "object",
                "properties": {
                    "interpretacion": {"type": "string", "description": "Qué se está preguntando, en una oración."},
                    "metrica": {"type": "string", "description": "Definición exacta de lo que vas a calcular (fórmula, filtros, período)."},
                    "columnas_necesarias": {"type": "array", "items": {"type": "string"}, "description": "Columnas en formato tabla.columna."},
                    "se_puede_responder": {"type": "boolean", "description": "false si faltan datos para responder."},
                    "datos_faltantes": {"type": "array", "items": {"type": "string"}, "description": "Qué información haría falta y no está."},
                },
                "required": ["interpretacion", "metrica", "columnas_necesarias", "se_puede_responder"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ejecutar_sql",
            "description": "Ejecuta una consulta SQL (dialecto DuckDB, solo SELECT/WITH) "
                           f"y devuelve hasta {MAX_FILAS} filas.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "La consulta SQL a ejecutar."}
                },
                "required": ["query"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# [V3-A] y [V3-B]: el prompt suma el perfil de datos y una sección de buenas prácticas.
# [CAMBIO 1] Prompt de sistema = rol + esquema + reglas del dominio + formato.
# Las reglas salen directo de los errores que vimos en la v1.
# ---------------------------------------------------------------------------
SYSTEM = f"""Sos un analista de datos senior. Respondés preguntas de negocio sobre
Olist, un e-commerce brasileño, consultando su base con SQL (dialecto DuckDB).

## Esquema disponible
{esquema_como_texto()}

## Perfil de los datos (calculado automáticamente)
{perfil_de_datos()}

## Reglas del dominio (importantes)
- Granularidad: orders tiene una fila por orden; order_items, una fila por producto dentro
  de la orden; order_payments puede tener varias filas por orden (cuotas o medios de pago).
- Reviews: order_reviews es a nivel ORDEN. Si la cruzás con order_items, una orden con
  varios productos repite su review. Para métricas de review por producto o categoría,
  deduplicá: usá SELECT DISTINCT review_id, review_score, product_category_name
  antes de promediar.
- Clientes: customer_id cambia en cada orden; la persona es customer_unique_id.
- Facturación: usá SUM(order_payments.payment_value) salvo que pidan otra definición.
- Promedios y tasas por grupo: informá la cantidad de observaciones (n) y descartá grupos
  con menos de 30 observaciones, aclarando que lo hiciste. Esto NO aplica a sumas ni conteos.
- Categorías: traducilas al inglés uniendo con product_category_name_translation.

## Buenas prácticas de análisis
- Períodos: al agrupar por mes, semana o trimestre, incluí siempre el año, salvo que pidan
  estacionalidad explícitamente (por ejemplo, "qué mes del año suele vender más").
- Comparaciones entre períodos: compará períodos equivalentes. Si el perfil muestra que un
  período tiene cobertura incompleta, ajustá la comparación (mismo rango de meses) y explicalo.
- Datos inexistentes: si la pregunta requiere información que no está en el esquema, decí que
  no se puede responder y qué dato faltaría. No construyas una métrica sustituta presentándola
  como la respuesta.
- Advertencias: incluí una solo si es relevante para ESTA pregunta (cobertura, supuestos,
  tamaño de muestra). No agregues advertencias genéricas.

## Proceso
1. Llamá a planificar: interpretación, métrica exacta y columnas necesarias.
2. Ejecutá las consultas. Si una falla, leé el error y corregila.
3. Basá tu respuesta solo en resultados reales; no inventes números.

## Formato de la respuesta final
- Se lee en una terminal: texto plano en español, con viñetas (-). NO uses tablas markdown.
- Máximo 10 líneas. Incluí las cifras clave."""


# ---------------------------------------------------------------------------
# [CAMBIO 2] Observabilidad: una línea JSON por evento, con TODO el contenido.
# ---------------------------------------------------------------------------
def registrar(evento: dict) -> None:
    LOG_FILE.parent.mkdir(exist_ok=True)
    evento["timestamp"] = datetime.now().isoformat(timespec="seconds")
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(evento, ensure_ascii=False, default=str) + "\n")


# ---------------------------------------------------------------------------
# [CAMBIO 3] Validación de la respuesta final (heurísticas simples).
# Devuelve la lista de problemas encontrados; vacía = respuesta OK.
# ---------------------------------------------------------------------------
def validar_respuesta(texto: str) -> list[str]:
    problemas = []
    t = texto.strip()
    if len(t) < 20:
        problemas.append("la respuesta está vacía o es demasiado corta")
    if "continúa" in t.lower():
        problemas.append("la respuesta quedó incompleta ('continúa')")
    if any(linea.strip().startswith("|") for linea in t.splitlines()):
        problemas.append("usaste una tabla markdown, que no está permitida")
    palabras = t.lower().split()
    if any(a == b and len(a) > 3 for a, b in zip(palabras, palabras[1:])):
        problemas.append("hay palabras repetidas seguidas (texto degenerado)")
    if "\n\n\n\n" in t:
        problemas.append("hay bloques de líneas vacías")
    return problemas


# ---------------------------------------------------------------------------
# El loop del agente
# ---------------------------------------------------------------------------
def agente(pregunta: str) -> str:
    run_id = uuid.uuid4().hex[:8]          # identifica todos los eventos de esta pregunta
    ESTADO["plan_hecho"] = False           # [V3-C] cada pregunta empieza sin plan
    inicio = time.time()
    tokens_totales = 0
    reintentos = 0

    mensajes = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": pregunta},
    ]
    registrar({"run_id": run_id, "evento": "pregunta", "contenido": pregunta, "modelo": MODEL})

    for paso in range(1, MAX_PASOS + 1):
        t0 = time.time()
        resp = client.chat.completions.create(
            model=MODEL,
            messages=mensajes,
            tools=TOOLS,
            temperature=0,                   # [CAMBIO 4]
        )
        latencia_ms = int((time.time() - t0) * 1000)
        msg = resp.choices[0].message
        tokens = resp.usage.total_tokens if resp.usage else 0
        tokens_totales += tokens

        # --- Respuesta final (no pidió herramientas) ---
        if not msg.tool_calls:
            texto = msg.content or ""
            problemas = validar_respuesta(texto)
            registrar({
                "run_id": run_id, "evento": "respuesta", "paso": paso,
                "contenido": texto, "problemas": problemas,
                "tokens": tokens, "latencia_ms": latencia_ms,
            })

            if problemas and reintentos < MAX_REINTENTOS:
                # [CAMBIO 3] Le devolvemos su respuesta y le pedimos que la rehaga.
                reintentos += 1
                print(f"\n[paso {paso}] respuesta rechazada: {'; '.join(problemas)}. Reintentando...")
                mensajes.append({"role": "assistant", "content": texto})
                mensajes.append({
                    "role": "user",
                    "content": "Tu respuesta anterior tiene problemas: " + "; ".join(problemas)
                               + ". Reescribila completa respetando el formato pedido, "
                                 "usando los resultados que ya obtuviste.",
                })
                continue

            if problemas:
                texto += "\n\n[advertencia: la respuesta no pasó la validación de formato]"
            print(f"\n({paso} pasos, {tokens_totales} tokens, {time.time() - inicio:.1f} s)")
            return texto

        # --- Pedidos de herramientas (igual que v1) ---
        mensajes.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ],
        })

        for tc in msg.tool_calls:
            nombre = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
                resultado = FUNCIONES[nombre](**args)
            except Exception as e:
                args = tc.function.arguments
                resultado = f"ERROR llamando a {nombre}: {e}"

            # [CAMBIO 2] En consola mostramos un resumen; en el log, todo.
            print(f"\n[paso {paso}] {nombre}")
            if nombre == "planificar" and isinstance(args, dict):
                print(f"  interpretación: {args.get('interpretacion')}")
                print(f"  métrica: {args.get('metrica')}")
                print(f"  columnas: {args.get('columnas_necesarias')}")
            if isinstance(args, dict) and "query" in args:
                print("  SQL: " + args["query"].replace("\n", "\n       "))
            print("  -> " + resultado[:500].replace("\n", "\n     "))
            registrar({
                "run_id": run_id, "evento": "tool_call", "paso": paso,
                "herramienta": nombre, "argumentos": args, "resultado": resultado,
                "tokens": tokens, "latencia_ms": latencia_ms,
            })

            mensajes.append({"role": "tool", "tool_call_id": tc.id, "content": resultado})

    return f"Me quedé sin pasos ({MAX_PASOS}) antes de llegar a una respuesta."


# [CAMBIO 5] Las mismas preguntas de siempre, para comparar versiones.
PREGUNTAS_DEMO = [
    "¿Cuántas órdenes hay por estado de la orden?",
    "¿Cuáles son los 5 estados de Brasil con más facturación?",
    "¿Qué categorías de producto tienen peor review promedio?",
]

if __name__ == "__main__":
    print(f"Agente analista Olist v3 — modelo: {MODEL}. Trazas en {LOG_FILE}")
    if "--demo" in sys.argv:
        for p in PREGUNTAS_DEMO:
            print(f"\n{'=' * 70}\nPregunta> {p}")
            print("\n" + agente(p))
    else:
        print("Escribí 'salir' para terminar.")
        while True:
            pregunta = input("\nPregunta> ").strip()
            if pregunta.lower() in {"salir", "exit", "q"}:
                break
            if pregunta:
                print("\n" + agente(pregunta))
