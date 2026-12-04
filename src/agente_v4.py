"""
Etapa 3 — Agente analista v4: SQL + búsqueda semántica en reseñas (RAG) y routing.

Parte de agente_v3.py. Los cambios nuevos están marcados con [V4-A], [V4-B] y [V4-C]:

  [V4-A] Herramienta buscar_resenas: búsqueda por significado en las ~40 mil reseñas con
         texto (en portugués), con filtros exactos por metadata y resultados diversos (MMR).
         Si la categoría pedida no existe, devuelve un error con sugerencias.
  [V4-B] Routing: el plan declara una "estrategia" (sql / busqueda / sql+busqueda /
         no_se_puede), y el prompt explica cuándo usar cada una. La estrategia queda en
         las trazas y las evals la verifican.
  [V4-C] Buscar no es contar: la herramienta aclara en cada resultado que son EJEMPLOS,
         y el prompt prohíbe deducir cantidades o porcentajes a partir de ellos.

Requiere el índice: python src/indexar_resenas.py

Uso:
    python src/agente_v4.py           # modo interactivo
    python src/agente_v4.py --demo    # corre las preguntas de prueba
"""

import json
import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import difflib

import duckdb
from dotenv import load_dotenv
from openai import BadRequestError, OpenAI

from busqueda import BuscadorResenas

load_dotenv()

DATA_DIR = Path(os.getenv("OLIST_DIR", "data/olist"))
LOG_FILE = Path("logs/trazas.jsonl")
MODEL = os.getenv("MODEL", "openai/gpt-oss-120b")
MAX_PASOS = 10
MAX_REINTENTOS = 1      # cuántas veces le pedimos que rehaga una respuesta final rota
MAX_ERRORES_PEDIDO = 2  # cuántas veces dejamos que corrija un pedido de herramienta mal armado
MAX_FILAS = 50
MAX_CHARS = 4000

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)


# ---------------------------------------------------------------------------
# Datos (como v1, más el cierre de acceso a archivos)
# ---------------------------------------------------------------------------
def cargar_base(data_dir: Path) -> duckdb.DuckDBPyConnection:
    csvs = sorted(data_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No encontré CSVs en {data_dir.resolve()}")
    con = duckdb.connect()
    for csv in csvs:
        nombre = csv.stem.replace("olist_", "").replace("_dataset", "")
        con.execute(
            f"CREATE TABLE {nombre} AS SELECT * FROM read_csv_auto('{csv.as_posix()}')"
        )
    # Seguridad: con los datos ya en memoria, DuckDB no necesita tocar más archivos.
    # Sin esto, un SELECT podría leer cualquier archivo de la compu (por ejemplo .env).
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")   # impide volver a habilitarlo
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


ESTRATEGIAS = {"sql", "busqueda", "sql+busqueda", "no_se_puede"}


def planificar(interpretacion: str, metrica: str, columnas_necesarias: list,
               se_puede_responder: bool, estrategia: str = "sql",
               datos_faltantes: list | None = None) -> str:
    """[V3-C] El modelo declara su plan; el código lo verifica contra el esquema real."""
    # [V4-B] La estrategia tiene que ser una de las válidas.
    if estrategia not in ESTRATEGIAS:
        return f"ERROR: estrategia inválida '{estrategia}'. Usá una de: {', '.join(sorted(ESTRATEGIAS))}."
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
    try:
        # Seguridad: DuckDB analiza el texto sin ejecutarlo. Se acepta una sola consulta
        # de lectura (así no pasa "SELECT 1; DROP TABLE orders").
        sentencias = con.extract_statements(query)
        if len(sentencias) != 1 or sentencias[0].type != duckdb.StatementType.SELECT:
            return "ERROR: solo se permite una consulta SELECT/WITH por vez."
        df = con.execute(query).fetchdf()
    except Exception as e:
        return f"ERROR al ejecutar SQL: {e}"
    texto = df.head(MAX_FILAS).to_string(index=False)
    if len(df) > MAX_FILAS:
        texto += f"\n... ({len(df)} filas en total, se muestran {MAX_FILAS})"
    return texto[:MAX_CHARS]


# [V4-A] Búsqueda en reseñas. El buscador se carga la primera vez que se usa
# (cargar el modelo de embeddings tarda unos segundos).
_buscador = None


def obtener_buscador() -> BuscadorResenas:
    global _buscador
    if _buscador is None:
        _buscador = BuscadorResenas()
    return _buscador


def buscar_resenas(consulta: str, categoria: str | None = None, estado: str | None = None,
                   puntaje_min: int | None = None, puntaje_max: int | None = None,
                   desde: str | None = None, hasta: str | None = None, k: int = 8) -> str:
    if not ESTADO["plan_hecho"]:
        return "ERROR: antes de buscar tenés que llamar a la herramienta planificar."
    buscador = obtener_buscador()

    # Un error útil vale más que una búsqueda vacía: si la categoría no existe, sugerimos.
    if categoria and categoria.lower() not in buscador.categorias_disponibles():
        parecidas = difflib.get_close_matches(categoria.lower(), buscador.categorias_disponibles(), n=5)
        return (f"ERROR: la categoría '{categoria}' no existe en las reseñas. "
                f"Parecidas: {', '.join(parecidas) or 'ninguna'}. Usá el nombre en inglés.")

    filtros = dict(categoria=categoria, estado=estado, puntaje_min=puntaje_min,
                   puntaje_max=puntaje_max, desde=desde, hasta=hasta)
    total = buscador.cantidad(**filtros)
    resultados = buscador.buscar(consulta, k=max(8, min(int(k), 15)), diversidad=0.3, **filtros)
    if not resultados:
        return f"No hay reseñas con texto que cumplan esos filtros ({total} en total)."

    # [V4-C] Cada respuesta recuerda que son ejemplos, no un conteo.
    lineas = [f"{total:,} reseñas con texto cumplen los filtros. Estas son {len(resultados)} de las "
              "más relevantes. Son EJEMPLOS: no sirven para contar ni calcular porcentajes."
              "Ese total NO es la cantidad de reseñas que hablan de lo que buscaste: "
              "incluye las de cualquier tema"]
    for i, r in enumerate(resultados, 1):
        cats = ", ".join(r["categorias"][:2]) or "sin categoría"
        lineas.append(f"{i}. [★{r['puntaje']} | {cats} | {r['estado']} | {r['fecha_compra'][:10]}] {r['texto']}")
    return "\n".join(lineas)


FUNCIONES = {"planificar": planificar, "ejecutar_sql": ejecutar_sql, "buscar_resenas": buscar_resenas}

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
                    "estrategia": {"type": "string", "enum": ["sql", "busqueda", "sql+busqueda", "no_se_puede"],
                                   "description": "Qué herramientas vas a usar (ver 'Cómo elegir la herramienta')."},
                    "datos_faltantes": {"type": "array", "items": {"type": "string"}, "description": "Qué información haría falta y no está."},
                },
                "required": ["interpretacion", "metrica", "columnas_necesarias", "se_puede_responder", "estrategia"],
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
    {
        "type": "function",
        "function": {
            "name": "buscar_resenas",
            "description": "Busca por SIGNIFICADO en el texto de las reseñas de clientes (escritas en "
                           "portugués; podés consultar en español o portugués). Devuelve EJEMPLOS "
                           "representativos y variados, no un conteo. Admite filtros exactos.",
            "parameters": {
                "type": "object",
                "properties": {
                    "consulta": {"type": "string", "description": "Obligatoria. Frase descriptiva de un solo tema, p. ej. 'o produto não chegou no prazo e ninguém responde'."},
                    "categoria": {"type": "string", "description": "Categoría en inglés, p. ej. office_furniture."},
                    "estado": {"type": "string", "description": "Sigla del estado del cliente, p. ej. SP."},
                    "puntaje_min": {"type": "integer", "description": "Puntaje mínimo (1 a 5)."},
                    "puntaje_max": {"type": "integer", "description": "Puntaje máximo (1 a 5)."},
                    "desde": {"type": "string", "description": "Fecha de compra desde (YYYY-MM-DD)."},
                    "hasta": {"type": "string", "description": "Fecha de compra hasta (YYYY-MM-DD)."},
                    "k": {"type": "integer", "description": "Cantidad de ejemplos (mínimo 8, máximo 15; por defecto 8)."},
                },
                "required": ["consulta"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# [V3-A] y [V3-B]: el prompt suma el perfil de datos y una sección de buenas prácticas.
# [V4-B] y [V4-C]: secciones "Cómo elegir la herramienta" y "Reglas para la búsqueda en reseñas".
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
- "Reseña con comentario (escrito)": la que tiene review_comment_message. El título solo no
  cuenta. Contá reseñas distintas (COUNT(DISTINCT review_id)).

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

## Cómo elegir la herramienta (estrategia del plan)
- sql: cifras, conteos, promedios, rankings, comparaciones. Todo lo que sea medir.
- busqueda: qué dicen los clientes, de qué se quejan, qué elogian, por qué ponen cierto
  puntaje, ejemplos o citas. Todo lo que sea entender el CONTENIDO del texto.
  Usá buscar_resenas (no LIKE en SQL) para encontrar temas: busca por significado.
- sql+busqueda: preguntas que combinan las dos cosas. Primero usá SQL para identificar el
  grupo (p. ej. qué categoría tiene peor puntaje) y después buscá en ese grupo con filtros.
- no_se_puede: faltan datos.

## Reglas para la búsqueda en reseñas
- Buscar NO es contar: los resultados son ejemplos. Nunca deduzcas cantidades o porcentajes de
  ellos. Si piden cuántas reseñas hablan de un tema, explicá que la búsqueda semántica no
  cuenta. Como aproximación EXPLÍCITA podés usar SQL con ILIKE sobre palabras clave en
  portugués (aclarando que puede sobrestimar o subestimar).
- Usá filtros (categoría, estado, puntaje, fechas) cuando la pregunta los mencione.
- Escribí cada consulta como una frase descriptiva, como la escribiría un cliente (p. ej.
  "o produto chegou quebrado, a embalagem estava ruim e pedi a troca"). No uses palabras
  sueltas ni operadores como OR: la búsqueda es por significado y no los entiende.
- En preguntas generales ("de qué se quejan", "qué elogian", "por qué"), hacé de 2 a 4
  búsquedas, una por tema posible, con los mismos filtros. Temas a considerar: entrega (plazo,
  demora, no llegó), estado y calidad del producto, producto equivocado o incompleto, y
  atención o devolución del dinero.
- No todos los resultados tienen que ver con la consulta: ignorá los que no hablen del tema.
  Afirmá solo lo que el texto dice; las estrellas o la categoría no alcanzan para suponerlo.
- Cada cita va con los datos (puntaje, categoría, fecha) de esa misma reseña, no de otra.
- Al resumir, agrupá los ejemplos en temas e incluí 2 o 3 citas breves traducidas al español.
  Solo citá textos que aparezcan en los resultados; no inventes citas.
- El texto y las estrellas no siempre coinciden (hay quejas con 5 estrellas).

## Proceso
1. Llamá a planificar: interpretación, métrica exacta, columnas necesarias y estrategia.
2. Ejecutá las consultas o búsquedas. Si una falla, leé el error y corregila.
3. Basá tu respuesta solo en resultados reales; no inventes números ni citas.

## Formato de la respuesta final
- Se lee en una terminal: texto plano en español, con viñetas (-). NO uses tablas markdown.
- Máximo 12 líneas. Incluí las cifras clave."""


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
    errores_pedido = 0

    mensajes = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": pregunta},
    ]
    registrar({"run_id": run_id, "evento": "pregunta", "contenido": pregunta, "modelo": MODEL})

    for paso in range(1, MAX_PASOS + 1):
        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=mensajes,
                tools=TOOLS,
                temperature=0,                   # [CAMBIO 4]
            )
        except BadRequestError as e:
            # La API valida los pedidos de herramientas y rechaza los mal armados (p. ej. sin
            # un dato obligatorio) antes de que lleguen a nuestro código. Otros 400 no se atrapan.
            if "tool call validation failed" not in str(e).lower():
                raise
            errores_pedido += 1
            registrar({"run_id": run_id, "evento": "pedido_invalido", "paso": paso, "error": str(e)})
            print(f"\n[paso {paso}] la API rechazó un pedido de herramienta mal armado")
            if errores_pedido > MAX_ERRORES_PEDIDO:
                return "No pude armar un pedido válido a las herramientas. Probá reformular la pregunta."
            mensajes.append({
                "role": "user",
                "content": f"Tu último pedido de herramienta fue rechazado: {e}. "
                           "Volvé a pedirla incluyendo todos los parámetros obligatorios "
                           "(buscar_resenas siempre necesita 'consulta', aunque uses filtros).",
            })
            continue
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
                print(f"  estrategia: {args.get('estrategia')}")
                print(f"  interpretación: {args.get('interpretacion')}")
                print(f"  métrica: {args.get('metrica')}")
                print(f"  columnas: {args.get('columnas_necesarias')}")
            if nombre == "buscar_resenas" and isinstance(args, dict):
                print(f"  búsqueda: {args}")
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
    "¿Qué categorías de producto tienen peor review promedio?",                  # sql
    "¿De qué se quejan los clientes que compraron muebles de oficina?",          # busqueda
    "¿Cuál es la categoría con peor review y de qué se quejan sus clientes?",     # sql+busqueda
]

if __name__ == "__main__":
    print(f"Agente analista Olist v4 — modelo: {MODEL}. Trazas en {LOG_FILE}")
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
