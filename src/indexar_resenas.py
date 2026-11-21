"""
Etapa 3 — Paso 1: indexar las reseñas para búsqueda semántica.

Qué hace:
  1. Junta cada reseña con comentario y su metadata (puntaje, fecha, estado, categorías).
  2. Convierte cada texto en un vector (embedding) con un modelo multilingüe que corre
     en tu compu (no usa API, no tiene costo).
  3. Guarda el índice en data/indice/: los vectores (.npy) y la metadata (.parquet).

Se corre UNA vez (o cuando cambian los datos):
    python src/indexar_resenas.py

La primera vez descarga el modelo (~470 MB) y tarda unos minutos.

Decisiones de diseño (para defender en una entrevista):
  - Sin chunking: las reseñas miden 69 caracteres en promedio (máx. 208).
    Cada reseña es un documento; partirlas solo perdería contexto.
  - Modelo multilingüe (intfloat/multilingual-e5-small): las reseñas están en portugués
    y las preguntas pueden venir en español. Un modelo multilingüe ubica textos con
    el mismo significado cerca, sin importar el idioma.
  - Los modelos e5 esperan prefijos: "passage: " para los documentos y "query: " para
    las búsquedas. Si no se ponen, la calidad baja. Es un detalle que se olvida seguido.
  - Vectores normalizados: así la similitud coseno es un simple producto punto.
  - Sin base de datos vectorial: con 41 mil vectores de 384 dimensiones (~60 MB) alcanza
    con numpy en memoria. Una base vectorial (pgvector, Chroma, OpenSearch) se justifica
    con millones de documentos o actualizaciones frecuentes.
"""

import time
from pathlib import Path

import duckdb
import numpy as np

DATA_DIR = Path("data/olist")
INDICE_DIR = Path("data/indice")
MODELO = "intfloat/multilingual-e5-small"


def cargar_modelo():
    # Import adentro de la función: es una librería pesada y solo se usa acá.
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODELO)


def construir_metadata(con: duckdb.DuckDBPyConnection):
    for csv in DATA_DIR.glob("*.csv"):
        nombre = csv.stem.replace("olist_", "").replace("_dataset", "")
        con.execute(f"CREATE OR REPLACE VIEW {nombre} AS SELECT * FROM read_csv_auto('{csv.as_posix()}')")

    # Una fila por reseña con texto. Una orden puede tener productos de varias
    # categorías, así que las categorías se guardan como lista.
    con.execute(
        """
        CREATE OR REPLACE TABLE resenas AS
        WITH r AS (
            SELECT review_id, order_id, review_score, review_comment_title, review_comment_message,
                   ROW_NUMBER() OVER (PARTITION BY review_id ORDER BY review_creation_date) AS rn
            FROM order_reviews
            WHERE review_comment_message IS NOT NULL
        ),
        cats AS (
            SELECT i.order_id,
                   list_distinct(list(COALESCE(t.product_category_name_english, p.product_category_name))) AS categorias
            FROM order_items i
            JOIN products p USING (product_id)
            LEFT JOIN product_category_name_translation t USING (product_category_name)
            WHERE p.product_category_name IS NOT NULL
            GROUP BY 1
        )
        SELECT r.review_id, r.order_id, r.review_score AS puntaje,
               CAST(o.order_purchase_timestamp AS DATE) AS fecha_compra,
               c.customer_state AS estado,
               COALESCE(cats.categorias, []) AS categorias,
               COALESCE(r.review_comment_title, '') AS titulo,
               r.review_comment_message AS texto
        FROM r
        JOIN orders o USING (order_id)
        JOIN customers c USING (customer_id)
        LEFT JOIN cats USING (order_id)
        WHERE r.rn = 1                      -- hay review_id repetidos: nos quedamos con uno
        ORDER BY r.review_id                -- el orden fija qué vector corresponde a qué fila
        """
    )
    return con.execute("SELECT * FROM resenas").fetchdf()


def main():
    INDICE_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    print("1/3 Armando la metadata de las reseñas...")
    meta = construir_metadata(con)
    print(f"    {len(meta):,} reseñas con texto")

    print(f"2/3 Calculando embeddings con {MODELO} (la primera vez descarga el modelo)...")
    modelo = cargar_modelo()
    textos = [
        f"passage: {t}. {m}" if t else f"passage: {m}"
        for t, m in zip(meta["titulo"], meta["texto"])
    ]
    t0 = time.time()
    vectores = modelo.encode(
        textos, batch_size=128, normalize_embeddings=True, show_progress_bar=True
    ).astype(np.float32)
    print(f"    {vectores.shape[0]:,} vectores de {vectores.shape[1]} dimensiones en {time.time() - t0:.0f} s")

    print("3/3 Guardando el índice...")
    np.save(INDICE_DIR / "embeddings.npy", vectores)
    con.execute(f"COPY resenas TO '{(INDICE_DIR / 'metadata.parquet').as_posix()}' (FORMAT PARQUET)")
    print(f"    Listo: {INDICE_DIR}/embeddings.npy y {INDICE_DIR}/metadata.parquet")


if __name__ == "__main__":
    main()
