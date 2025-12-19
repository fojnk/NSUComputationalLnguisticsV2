from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from .embeddings import embed


def search(query: str, index, top_k: int = 5):
    # Проверка на пустой индекс
    if not index or len(index.get("meta", [])) == 0:
        return []
    
    vectors = index["vectors"]
    # Проверка на пустой массив векторов
    if len(vectors) == 0:
        return []
    
    query_vec = embed([query])[0]
    
    # Убеждаемся, что vectors - это 2D массив
    if len(vectors.shape) == 1:
        vectors = vectors.reshape(1, -1)
    
    sims = cosine_similarity([query_vec], vectors)[0]

    ranked = sorted(
        zip(sims, index["meta"]),
        key=lambda x: x[0],
        reverse=True,
    )

    return ranked[:top_k]


