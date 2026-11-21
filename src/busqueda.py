"""
Etapa 3 — Paso 2: buscar reseñas por significado (búsqueda semántica).

Se usa de dos formas:
  - Desde la terminal, para probar a mano cómo recupera:
        python src/busqueda.py "el producto llegó roto"
        python src/busqueda.py "demora en la entrega" --categoria office_furniture --puntaje-max 2
  - Como herramienta del agente (etapa siguiente).

Cómo funciona una búsqueda:
  1. Se FILTRA por metadata (categoría, estado, puntaje, fechas). Es un filtro exacto,
     como un WHERE de SQL.
  2. La consulta se convierte en vector con el mismo modelo que los documentos
     (con el prefijo "query: ").
  3. Se calcula la similitud coseno con cada reseña que pasó el filtro y se devuelven
     las k más parecidas.

Filtrar ANTES de buscar ("pre-filtering") garantiza que los k resultados cumplan el
filtro. Si se filtrara después, podrían quedar menos de k.

Diversidad (MMR, Maximal Marginal Relevance): en vez de devolver las k más parecidas a
la consulta (que suelen ser casi copias: "Entrega atrasada" x3), elige de a una la
reseña que mejor equilibra "parecida a la consulta" con "distinta de las ya elegidas".
  python src/busqueda.py "entrega atrasada" --diversidad 0.3
"""

import argparse
from pathlib import Path

import duckdb
import numpy as np

INDICE_DIR = Path("data/indice")
MODELO = "intfloat/multilingual-e5-small"


def cargar_modelo():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODELO)


class BuscadorResenas:
    def __init__(self, indice_dir: Path = INDICE_DIR):
        if not (indice_dir / "embeddings.npy").exists():
            raise FileNotFoundError(
                f"No encontré el índice en {indice_dir}. Corré primero: python src/indexar_resenas.py"
            )
        self.vectores = np.load(indice_dir / "embeddings.npy")
        self.meta = duckdb.execute(
            f"SELECT * FROM read_parquet('{(indice_dir / 'metadata.parquet').as_posix()}')"
        ).fetchdf()
        assert len(self.meta) == len(self.vectores), "La metadata y los vectores no coinciden"
        self.modelo = cargar_modelo()

    def _mascara(self, categoria=None, estado=None, puntaje_min=None,
                 puntaje_max=None, desde=None, hasta=None) -> np.ndarray:
        """Filtro exacto por metadata: True para las reseñas que lo cumplen."""
        mascara = np.ones(len(self.meta), dtype=bool)
        if categoria:
            cat = categoria.lower().strip()
            mascara &= self.meta["categorias"].apply(lambda cs: cat in [c.lower() for c in cs]).to_numpy()
        if estado:
            mascara &= (self.meta["estado"].str.upper() == estado.upper()).to_numpy()
        if puntaje_min is not None:
            mascara &= (self.meta["puntaje"] >= puntaje_min).to_numpy()
        if puntaje_max is not None:
            mascara &= (self.meta["puntaje"] <= puntaje_max).to_numpy()
        if desde:
            mascara &= (self.meta["fecha_compra"].astype(str) >= desde).to_numpy()
        if hasta:
            mascara &= (self.meta["fecha_compra"].astype(str) <= hasta).to_numpy()
        return mascara

    def cantidad(self, **filtros) -> int:
        """Cuántas reseñas cumplen los filtros (para dar contexto: '8 de 1.265')."""
        return int(self._mascara(**filtros).sum())

    @staticmethod
    def _mmr(vectores: np.ndarray, similitudes: np.ndarray, k: int, diversidad: float) -> list[int]:
        """Elige k posiciones equilibrando relevancia y diversidad.
        diversidad = 0 -> solo relevancia; diversidad = 1 -> solo variedad."""
        pool = list(np.argsort(-similitudes)[: k * 5])   # solo consideramos los más relevantes
        elegidos: list[int] = []
        while pool and len(elegidos) < k:
            if not elegidos:
                mejor = pool[0]
            else:
                parecido_a_elegidos = (vectores[pool] @ vectores[elegidos].T).max(axis=1)
                puntaje = (1 - diversidad) * similitudes[pool] - diversidad * parecido_a_elegidos
                mejor = pool[int(np.argmax(puntaje))]
            elegidos.append(mejor)
            pool.remove(mejor)
        return elegidos

    def categorias_disponibles(self) -> set[str]:
        return {c.lower() for cs in self.meta["categorias"] for c in cs}

    def buscar(self, consulta: str, k: int = 8, diversidad: float | None = None,
               **filtros) -> list[dict]:
        """filtros: categoria, estado, puntaje_min, puntaje_max, desde, hasta (YYYY-MM-DD).
        diversidad: None = solo relevancia; 0.3 es un buen valor para resultados variados."""
        # 1. Filtro exacto por metadata
        candidatos = np.flatnonzero(self._mascara(**filtros))
        if len(candidatos) == 0:
            return []

        # 2. Vector de la consulta (prefijo "query: " que espera el modelo e5)
        q = self.modelo.encode([f"query: {consulta}"], normalize_embeddings=True)[0].astype(np.float32)

        # 3. Similitud coseno = producto punto (los vectores están normalizados)
        vectores = self.vectores[candidatos]
        similitudes = vectores @ q
        if diversidad:
            top = self._mmr(vectores, similitudes, k, diversidad)
        else:
            top = np.argsort(-similitudes)[:k]

        resultados = []
        for pos in top:
            fila = self.meta.iloc[candidatos[pos]]
            resultados.append({
                "review_id": fila["review_id"],
                "similitud": round(float(similitudes[pos]), 3),
                "puntaje": int(fila["puntaje"]),
                "categorias": list(fila["categorias"]),
                "estado": fila["estado"],
                "fecha_compra": str(fila["fecha_compra"]),
                "texto": (f"{fila['titulo']}. " if fila["titulo"] else "") + fila["texto"],
            })
        return resultados


def main():
    parser = argparse.ArgumentParser(description="Buscar reseñas por significado")
    parser.add_argument("consulta")
    parser.add_argument("-k", type=int, default=8)
    parser.add_argument("--categoria")
    parser.add_argument("--estado")
    parser.add_argument("--puntaje-min", type=int)
    parser.add_argument("--puntaje-max", type=int)
    parser.add_argument("--diversidad", type=float, help="0 a 1; p. ej. 0.3 para resultados variados")
    args = parser.parse_args()

    buscador = BuscadorResenas()
    resultados = buscador.buscar(
        args.consulta, k=args.k, diversidad=args.diversidad,
        categoria=args.categoria, estado=args.estado,
        puntaje_min=args.puntaje_min, puntaje_max=args.puntaje_max,
    )
    filtros = dict(categoria=args.categoria, estado=args.estado,
                   puntaje_min=args.puntaje_min, puntaje_max=args.puntaje_max)
    print(f'\nConsulta: "{args.consulta}" — {len(resultados)} resultados '
          f'(de {buscador.cantidad(**filtros):,} reseñas que cumplen los filtros)\n')
    for r in resultados:
        print(f"[{r['similitud']:.3f}] ★{r['puntaje']}  {r['estado']}  {', '.join(r['categorias'][:2])}")
        print(f"    {r['texto']}\n")


if __name__ == "__main__":
    main()
