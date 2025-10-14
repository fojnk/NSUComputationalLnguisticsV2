import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")


def get_chunks(text: str, max_words: int = 200) -> list[str]:
    """
    Разбивает длинный текст на фрагменты (чанки) по количеству слов.
    :param text: исходный текст
    :param max_words: максимальное количество слов в одном фрагменте
    :return: список строк (фрагментов текста)
    """
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_words):
        chunk = " ".join(words[i:i + max_words])
        chunks.append(chunk)
    return chunks


def get_embeddings(texts: list[str]) -> list[np.ndarray]:
    """
    Получает эмбеддинги для списка текстов.
    :param texts: список строк
    :return: список numpy-векторов
    """
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return embeddings


def cos_compare(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Вычисляет косинусное сходство между двумя эмбеддингами.
    :param vec1: первый вектор
    :param vec2: второй вектор
    :return: значение косинусного сходства (от -1 до 1)
    """
    similarity = cosine_similarity([vec1], [vec2])[0][0]
    return float(similarity)
