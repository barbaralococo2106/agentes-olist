"""
Etapa 4 — Evals del agente analista.

Corre cada caso de evals/casos.yaml contra una versión del agente y lo mide de 3 formas:

  1. Ejecución (determinística, DIAGNÓSTICA): ¿alguna consulta SQL del agente devolvió
     el mismo resultado que la consulta de referencia? Es la métrica estándar de
     text-to-SQL ("execution accuracy"), pero un agente puede llegar bien por otro camino
     (p. ej. contar en SQL y calcular el porcentaje en el texto). Por eso sirve para
     diagnosticar, pero no decide si el caso aprueba.
  2. Valores (determinística): ¿las cifras y nombres clave de la referencia aparecen
     en la respuesta final que lee el usuario?
  3. Juez (LLM-as-judge): otro modelo compara la respuesta con la referencia y decide
     correcta / parcial / incorrecta. Capta lo que las reglas fijas no ven
     (p. ej. el caso sin datos), pero es menos confiable: por eso no es la única métrica.
     En preguntas sobre texto (RAG) el juez recibe también las reseñas que recuperó el
     agente, para verificar FIDELIDAD: que la respuesta no invente temas, citas ni cifras.
  4. Ruta (determinística): ¿el agente usó las herramientas adecuadas (sql, busqueda,
     sql+busqueda) y los filtros esperados? Solo en casos con "rutas_validas".

Sets de casos:
  desarrollo  (evals/casos.yaml)            -> se usa para mejorar el agente
  validacion  (evals/casos_validacion.yaml) -> para elegir cambios (se "gasta" al usarlo para corregir)
  test        (evals/casos_test.yaml)       -> medición final; nunca se usa para corregir
  rag         (evals/casos_rag.yaml)        -> preguntas sobre el texto de las reseñas (v4+)

Uso (desde la raíz del repo, con el .venv activo):
    python evals/run_evals.py --agente v2
    python evals/run_evals.py --agente v2 --set validacion
    python evals/run_evals.py --agente v3 --set test
    python evals/run_evals.py --agente v2 --repeticiones 3
    python evals/run_evals.py --agente v2 --casos c02,c10
    python evals/run_evals.py --agente v2 --sin-juez
"""

import argparse
import contextlib
import importlib
import io
import json
import math
import os
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import openai
import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

SETS = {
    "desarrollo": RAIZ / "evals" / "casos.yaml",
    "validacion": RAIZ / "evals" / "casos_validacion.yaml",
    "test": RAIZ / "evals" / "casos_test.yaml",
    "rag": RAIZ / "evals" / "casos_rag.yaml",
}
RESULTADOS_DIR = RAIZ / "evals" / "resultados"
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-20b")


# ---------------------------------------------------------------------------
# Llamadas al modelo: reintentos ante rate limit + conteo de llamadas y tokens
# ---------------------------------------------------------------------------
class LimiteDiario(Exception):
    """El proveedor pide esperar demasiado: probablemente se agotó la cuota del día."""


def llamar_con_reintentos(fn, **kwargs):
    for intento in range(6):
        try:
            return fn(**kwargs)
        except openai.RateLimitError as e:
            espera = 5 * 2 ** intento
            try:
                espera = float(e.response.headers.get("retry-after", espera)) + 1
            except Exception:
                pass
            if espera > 120:
                raise LimiteDiario(f"la API pide esperar {espera / 60:.0f} minutos")
            print(f"    (límite de uso de la API: espero {espera:.0f} s y reintento)", file=sys.__stdout__)
            time.sleep(espera)
    raise RuntimeError("Se superó el límite de uso de la API varias veces seguidas.")


class Medidor:
    """Reemplaza client.chat.completions.create del agente para contar llamadas y tokens."""

    def __init__(self, crear_original):
        self.crear_original = crear_original
        self.reset()

    def reset(self):
        self.llamadas = 0
        self.tokens = 0

    def __call__(self, **kwargs):
        resp = llamar_con_reintentos(self.crear_original, **kwargs)
        self.llamadas += 1
        if getattr(resp, "usage", None):
            self.tokens += resp.usage.total_tokens or 0
        return resp


# ---------------------------------------------------------------------------
# Métrica 1: comparar resultados de SQL (execution accuracy)
# ---------------------------------------------------------------------------
def cerca(valor, referencia):
    return abs(valor - referencia) <= max(0.01 * abs(referencia), 0.011)


def sin_acentos(texto: str) -> str:
    """'São Paulo' -> 'sao paulo' (para comparar nombres sin depender de tildes)."""
    base = unicodedata.normalize("NFKD", texto)
    return "".join(ch for ch in base if not unicodedata.combining(ch)).lower().strip()


def _normalizar(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    try:
        return float(str(v))
    except ValueError:
        return sin_acentos(str(v))


def _misma_columna(ref_vals, ag_vals, ordenado):
    if len(ref_vals) != len(ag_vals):
        return False
    if not ordenado:
        clave = lambda x: (x is None, type(x).__name__, x if x is not None else 0)
        ref_vals, ag_vals = sorted(ref_vals, key=clave), sorted(ag_vals, key=clave)
    for r, a in zip(ref_vals, ag_vals):
        if isinstance(r, float) and isinstance(a, float):
            if not cerca(a, r):
                return False
        elif r != a:
            return False
    return True


def coincide(ref: pd.DataFrame, ag: pd.DataFrame, ordenado: bool) -> bool:
    """Cada columna de la referencia tiene que estar en alguna columna del agente
    (los nombres de columna no importan; columnas extra del agente se toleran)."""
    if ordenado:
        ag = ag.head(len(ref))
    if len(ag) != len(ref):
        return False
    cols_agente = [[_normalizar(v) for v in ag[c].tolist()] for c in ag.columns]
    for c in ref.columns:
        ref_vals = [_normalizar(v) for v in ref[c].tolist()]
        if not any(_misma_columna(ref_vals, av, ordenado) for av in cols_agente):
            return False
    return True


# ---------------------------------------------------------------------------
# Métrica 2: buscar los valores clave en el texto de la respuesta
# ---------------------------------------------------------------------------
SEP_MILES = re.compile(r"(?<=\d)[    ](?=\d{3}(?!\d))")


def _interpretar(tok):
    """'5.998.226,96' / '5,998,226.96' / '96 478' / '3,62' -> posibles floats."""
    if "," in tok and "." in tok:
        dec = "," if tok.rfind(",") > tok.rfind(".") else "."
        mil = "." if dec == "," else ","
        return {float(tok.replace(mil, "").replace(dec, "."))}
    for sep in (",", "."):
        if sep in tok:
            otro = "." if sep == "," else ","
            if re.fullmatch(rf"\d{{1,3}}(\{sep}\d{{3}})+", tok):
                opciones = {float(tok.replace(sep, ""))}       # separador de miles
                if tok.count(sep) == 1:
                    opciones.add(float(tok.replace(sep, ".")))  # o decimal (ambiguo)
                return opciones
            if tok.count(sep) == 1:
                return {float(tok.replace(sep, "."))}
            return set()
    return {float(tok)}


def numeros_en_texto(texto):
    t = SEP_MILES.sub("", texto)
    numeros = set()
    for tok in re.findall(r"\d[\d.,]*\d|\d", t):
        numeros |= _interpretar(tok)
    return numeros


def valores_en_respuesta(ref: pd.DataFrame, columnas, respuesta: str):
    """Devuelve (encontrados, total) de los valores clave de la referencia."""
    numeros = numeros_en_texto(respuesta)
    texto = sin_acentos(respuesta)
    encontrados = total = 0
    for c in columnas:
        for v in ref[c].tolist():
            total += 1
            v = _normalizar(v)
            if isinstance(v, float):
                encontrados += any(cerca(n, v) for n in numeros)
            elif v is not None:
                encontrados += v in texto
    return encontrados, total


# ---------------------------------------------------------------------------
# Métrica 3: LLM como juez
# ---------------------------------------------------------------------------
PROMPT_JUEZ = """Sos un evaluador estricto de un agente analista de datos.

Pregunta del usuario:
{pregunta}

Respuesta correcta de referencia:
{referencia}

Respuesta del agente:
{respuesta}

Criterios:
- "correcta": responde la pregunta y las cifras o nombres clave coinciden con la referencia.
  Diferencias de hasta 1% o de redondeo (por ejemplo 12,50 vs 12,56) cuentan como correctas,
  igual que formatos distintos (5.998.226,96 = 5 998 226,96).
- "parcial": va en la dirección correcta pero falta información o alguna cifra difiere.
- "incorrecta": cifras equivocadas, no responde lo que se preguntó o inventa datos.

Si abajo de la referencia aparecen "reseñas que recuperó el agente", la respuesta tiene que
estar respaldada por ellas: si inventa citas, temas o cifras que no surgen de esas reseñas
ni de la referencia, es "incorrecta".

Respondé SOLO con un JSON: {{"veredicto": "correcta" | "parcial" | "incorrecta", "motivo": "una oración"}}"""


def juzgar(client, caso, referencia, respuesta):
    prompt = PROMPT_JUEZ.format(pregunta=caso["pregunta"], referencia=referencia, respuesta=respuesta)
    try:
        resp = llamar_con_reintentos(
            client.chat.completions.create,
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        data = json.loads(resp.choices[0].message.content)
        return data.get("veredicto", "error_juez"), data.get("motivo", "")
    except Exception as e:
        return "error_juez", f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# Métrica 4: ruta (qué herramientas usó el agente)
# ---------------------------------------------------------------------------
def ruta_real(herramientas):
    usa_sql = "ejecutar_sql" in herramientas
    usa_busqueda = "buscar_resenas" in herramientas
    if usa_sql and usa_busqueda:
        return "sql+busqueda"
    return "sql" if usa_sql else "busqueda" if usa_busqueda else "ninguna"


def filtros_usados(esperados, busquedas):
    """¿Alguna búsqueda usó todos los filtros esperados?"""
    for b in busquedas:
        args = {k: str(v).lower() for k, v in b["args"].items() if v is not None}
        if all(args.get(k) == str(v).lower() for k, v in esperados.items()):
            return True
    return False


# ---------------------------------------------------------------------------
# Correr un caso
# ---------------------------------------------------------------------------
def correr_caso(modulo, medidor, registro, caso, usar_juez):
    for lista in registro.values():
        lista.clear()
    consultas = registro["consultas"]
    medidor.reset()

    t0 = time.time()
    salida_agente = io.StringIO()
    error = ""
    try:
        with contextlib.redirect_stdout(salida_agente):   # silenciamos los prints del agente
            respuesta = modulo.agente(caso["pregunta"])
    except LimiteDiario:
        raise
    except Exception as e:
        respuesta, error = "", f"{type(e).__name__}: {e}"
    segundos = time.time() - t0

    fila = {
        "id": caso["id"], "dificultad": caso["dificultad"], "pregunta": caso["pregunta"],
        "ejecucion": None, "valores": None, "ruta": None, "ruta_real": ruta_real(registro["herramientas"]),
        "juez": None, "motivo_juez": "",
        "llamadas": medidor.llamadas, "tokens": medidor.tokens, "segundos": round(segundos, 1),
        "respuesta": respuesta, "consultas": json.dumps(consultas, ensure_ascii=False),
        "busquedas": json.dumps(registro["busquedas"], ensure_ascii=False, default=str), "error": error,
    }

    # Métrica 4: ruta y filtros
    if caso.get("rutas_validas"):
        fila["ruta"] = fila["ruta_real"] in caso["rutas_validas"]
        if caso.get("filtros_esperados"):
            fila["ruta"] = fila["ruta"] and filtros_usados(caso["filtros_esperados"], registro["busquedas"])

    if caso.get("sql_referencia"):
        ref = modulo.con.execute(caso["sql_referencia"]).fetchdf()
        referencia_txt = ref.to_string(index=False)
        if caso.get("nota_juez"):
            referencia_txt += f"\n\nRequisito adicional: {caso['nota_juez']}"
        columnas = caso.get("columnas_clave", list(ref.columns))

        # Métrica 1: ¿alguna consulta del agente coincide con la referencia?
        fila["ejecucion"] = False
        for q in consultas:
            try:
                if coincide(ref[columnas], modulo.con.execute(q).fetchdf(), caso.get("ordenado", False)):
                    fila["ejecucion"] = True
                    break
            except Exception:
                continue

        # Métrica 2: ¿los valores clave aparecen en la respuesta?
        encontrados, total = valores_en_respuesta(ref, columnas, respuesta)
        fila["valores"] = encontrados == total
        fila["valores_detalle"] = f"{encontrados}/{total}"
    else:
        referencia_txt = caso["respuesta_esperada"]

    # Para verificar fidelidad, el juez ve lo mismo que vio el agente.
    if registro["busquedas"]:
        recuperado = "\n\n".join(b["resultado"] for b in registro["busquedas"])[:6000]
        referencia_txt += f"\n\nReseñas que recuperó el agente (la respuesta debe estar respaldada por ellas):\n{recuperado}"

    # Métrica 3: juez
    if usar_juez and not error:
        fila["juez"], fila["motivo_juez"] = juzgar(modulo.client, caso, referencia_txt, respuesta)

    # Si el agente se rompió, el caso está fallado: no hay respuesta que juzgar, pero tiene
    # que contar en los promedios (si quedara vacío, saldría del cálculo e inflaría la nota).
    if error:
        if usar_juez:
            fila["juez"], fila["motivo_juez"] = "error", "el agente no llegó a responder"
        if fila["ruta"] is not None:
            fila["ruta"] = False

    return fila


# ---------------------------------------------------------------------------
# Reporte
# ---------------------------------------------------------------------------
def simbolo(v):
    return {True: "✓", False: "✗", None: "–"}.get(v, str(v))


def _puntaje_juez(serie):
    return serie.map({"correcta": 1, "parcial": 0.5}).fillna(0)


def imprimir_resumen(df, agente, modelo, nombre_set):
    reps = df["repeticion"].nunique()
    n_casos = df["id"].nunique()
    print(f"\n{'=' * 78}\nRESUMEN — agente {agente} ({modelo}), set {nombre_set}: "
          f"{n_casos} casos x {reps} corrida(s)\n{'=' * 78}")

    # Una tasa por corrida; si hay varias corridas, mostramos promedio y rango.
    def reportar(nombre, por_corrida):
        if por_corrida.empty:
            return
        texto = f"{por_corrida.mean():.0%}"
        if reps > 1:
            texto += f"  (rango entre corridas: {por_corrida.min():.0%} – {por_corrida.max():.0%})"
        print(f"{nombre:<34}{texto}")

    con_ref = df[df["ejecucion"].notna()]
    reportar("Ejecución (SQL correcto):", con_ref.groupby("repeticion")["ejecucion"].apply(lambda s: s.astype(bool).mean()))
    reportar("Valores en la respuesta:", con_ref.groupby("repeticion")["valores"].apply(lambda s: s.astype(bool).mean()))
    con_ruta = df[df["ruta"].notna()]
    reportar("Ruta y filtros correctos:", con_ruta.groupby("repeticion")["ruta"].apply(lambda s: s.astype(bool).mean()))
    juzgados = df[df["juez"].notna()]
    reportar("Juez (correcta=1, parcial=0.5):", juzgados.groupby("repeticion")["juez"].apply(lambda s: _puntaje_juez(s).mean()))

    print(f"Costo: {df['llamadas'].sum()} llamadas, {df['tokens'].sum():,} tokens, "
          f"{df['segundos'].mean():.1f} s promedio por pregunta")

    if len(juzgados):
        print("\nPor dificultad (juez = correcta):")
        for dif, g in juzgados.groupby("dificultad", sort=False):
            print(f"  {dif:<10} {(g['juez'] == 'correcta').sum()}/{len(g)}")

    # Un caso "aprueba" si lo que recibe el USUARIO es correcto: el juez dice correcta y,
    # cuando hay referencia, las cifras clave aparecen en la respuesta. La ejecución SQL
    # queda como diagnóstico (ver docstring).
    tiene_ref = df["valores"].notna()
    valores_ok = df["valores"].fillna(False).astype(bool)
    juez_ok_o_sin_juez = (df["juez"] == "correcta") | df["juez"].isna()
    aprueba = juez_ok_o_sin_juez & (~tiene_ref | valores_ok)
    aprueba &= df["ruta"].isna() | df["ruta"].fillna(False).astype(bool)
    roto = df["error"].fillna("") != ""
    aprueba &= ~roto
    tasa = aprueba.groupby(df["id"]).mean()
    fallan = tasa[tasa == 0].index.tolist()
    inestables = tasa[(tasa > 0) & (tasa < 1)]
    print("\nCasos que fallan siempre: " + (", ".join(fallan) if fallan else "ninguno"))
    if roto.any():
        print(f"Corridas en las que el agente se rompió (cuentan como falladas): {roto.sum()} "
              f"({', '.join(sorted(set(df.loc[roto, 'id'])))})")

    # Desacuerdos: el SQL coincide con la referencia pero el juez dice que no (o al revés).
    # Son los casos que más conviene revisar a mano: o el juez se equivocó,
    # o el agente consultó bien pero comunicó mal.
    juez_ok = df["juez"] == "correcta"
    ejec_ok = df["ejecucion"].fillna(False).astype(bool)
    hay_ambos = df["juez"].notna() & df["ejecucion"].notna()
    desacuerdos = sorted(set(df.loc[hay_ambos & (juez_ok != ejec_ok), "id"]))
    print("Desacuerdos entre SQL y juez (revisar a mano): "
          + (", ".join(desacuerdos) if desacuerdos else "ninguno"))
    if reps > 1:
        print("Casos inestables (a veces sí, a veces no): "
              + (", ".join(f"{i} ({t:.0%})" for i, t in inestables.items()) if len(inestables) else "ninguno"))


def main():
    parser = argparse.ArgumentParser(description="Evals del agente analista")
    parser.add_argument("--agente", default="v2", help="versión del agente: v1, v2, ...")
    parser.add_argument("--set", default="desarrollo", choices=SETS.keys(), help="qué set de casos correr")
    parser.add_argument("--casos", help="ids separados por coma, p. ej. c01,c10")
    parser.add_argument("--repeticiones", type=int, default=1, help="cuántas veces correr cada caso")
    parser.add_argument("--sin-juez", action="store_true", help="no usar el LLM como juez")
    args = parser.parse_args()

    casos = yaml.safe_load(SETS[args.set].read_text(encoding="utf-8"))
    if args.casos:
        elegidos = set(args.casos.split(","))
        casos = [c for c in casos if c["id"] in elegidos]

    # Importamos el agente y "espiamos" sus herramientas y llamadas al modelo
    # sin modificar su código.
    modulo = importlib.import_module(f"agente_{args.agente}")
    medidor = Medidor(modulo.client.chat.completions.create)
    modulo.client.chat.completions.create = medidor

    # Registramos cada herramienta que usa el agente (sin modificar su código).
    registro = {"consultas": [], "herramientas": [], "busquedas": []}

    def espiar(nombre, funcion):
        def espia(**kwargs):
            resultado = funcion(**kwargs)
            exito = not str(resultado).startswith("ERROR")
            if nombre == "ejecutar_sql":
                registro["consultas"].append(kwargs.get("query", ""))
            if exito:
                registro["herramientas"].append(nombre)
                if nombre == "buscar_resenas":
                    registro["busquedas"].append({"args": kwargs, "resultado": resultado})
            return resultado
        return espia

    for nombre, funcion in list(modulo.FUNCIONES.items()):
        if nombre != "planificar":
            modulo.FUNCIONES[nombre] = espiar(nombre, funcion)

    print(f"Evaluando agente {args.agente} ({modulo.MODEL}) — set {args.set}, {len(casos)} casos "
          f"x {args.repeticiones} corrida(s). Juez: {'no' if args.sin_juez else JUDGE_MODEL}")

    filas = []
    try:
        for rep in range(1, args.repeticiones + 1):
            if args.repeticiones > 1:
                print(f"\n--- Corrida {rep} de {args.repeticiones} ---")
            print(f"\n{'caso':<5} {'dificultad':<12} {'ejec':^5} {'valores':^8} {'ruta':^14} {'juez':<11} {'llam':>4} {'tokens':>7} {'seg':>5}")
            for caso in casos:
                fila = correr_caso(modulo, medidor, registro, caso, not args.sin_juez)
                fila["repeticion"] = rep
                filas.append(fila)
                ruta_txt = "–" if fila["ruta"] is None else f"{simbolo(fila['ruta'])} {fila['ruta_real']}"
                print(f"{fila['id']:<5} {fila['dificultad']:<12} {simbolo(fila['ejecucion']):^5} "
                      f"{fila.get('valores_detalle', '–'):^8} {ruta_txt:^14} {str(fila['juez'] or '–'):<11} "
                      f"{fila['llamadas']:>4} {fila['tokens']:>7} {fila['segundos']:>5}"
                      + (f"  ERROR: {fila['error'][:60]}" if fila["error"] else ""))
    except LimiteDiario as e:
        print(f"\nCORTE: {e}. Probablemente se agotó la cuota gratuita del día. "
              "Guardo lo que se alcanzó a correr; probá de nuevo más tarde.")

    if not filas:
        return
    df = pd.DataFrame(filas)
    imprimir_resumen(df, args.agente, modulo.MODEL, args.set)

    RESULTADOS_DIR.mkdir(exist_ok=True)
    archivo = RESULTADOS_DIR / f"{args.agente}_{args.set}_{datetime.now():%Y%m%d_%H%M}.csv"
    df.to_csv(archivo, index=False)
    print(f"\nDetalle completo (respuestas, SQL, motivos del juez) en {archivo.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
