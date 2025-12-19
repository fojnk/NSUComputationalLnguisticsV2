import pickle
import os
import hashlib

from .node_to_text import node_to_text
from .embeddings import embed


def build_ontology_index(nodes, edges):
    nodes_by_uri = {n["id"]: n for n in nodes if "id" in n}

    texts = []
    meta = []

    for node in nodes:
        text = node_to_text(node, edges, nodes_by_uri)
        if not text.strip():
            continue

        texts.append(text)
        meta.append(
            {
                "node_id": node["id"],
                "text": text,
            }
        )

    vectors = embed(texts)

    return {
        "vectors": vectors,
        "meta": meta,
    }


def save_index(index, filepath):
    """Сохраняет индекс в файл."""
    with open(filepath, "wb") as f:
        pickle.dump(index, f)


def load_index(filepath):
    """Загружает индекс из файла."""
    with open(filepath, "rb") as f:
        return pickle.load(f)


def get_file_hash(filepath):
    """Вычисляет хеш файла для проверки изменений."""
    with open(filepath, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def get_or_build_index(ontology_path, index_cache_path=None):
    """
    Строит индекс или загружает из кэша, если он существует и актуален.
    
    Args:
        ontology_path: путь к файлу онтологии (graph.json)
        index_cache_path: путь к файлу кэша индекса (если None, используется ontology_path + '.index')
    
    Returns:
        индекс (dict с 'vectors' и 'meta')
    """
    if index_cache_path is None:
        index_cache_path = ontology_path + ".index"
    
    cache_hash_path = index_cache_path + ".hash"
    
    # Проверяем, существует ли кэш и актуален ли он
    if os.path.exists(index_cache_path) and os.path.exists(cache_hash_path):
        try:
            with open(cache_hash_path, "r") as f:
                cached_hash = f.read().strip()
            
            current_hash = get_file_hash(ontology_path)
            
            if cached_hash == current_hash:
                print(f"Загружаем индекс из кэша: {index_cache_path}")
                return load_index(index_cache_path)
            else:
                print("Онтология изменилась, пересчитываем индекс...")
        except Exception as e:
            print(f"Ошибка при проверке кэша: {e}, пересчитываем индекс...")
    
    # Строим новый индекс
    print("Строим индекс (эмбеддинги)...")
    from .ontology_loader import load_ontology
    
    nodes, edges = load_ontology(ontology_path)
    # Вывод статистики уже есть в load_ontology, поэтому не дублируем
    index = build_ontology_index(nodes, edges)
    
    # Сохраняем индекс и хеш
    print(f"   Сохраняем индекс в кэш: {index_cache_path}")
    save_index(index, index_cache_path)
    current_hash = get_file_hash(ontology_path)
    with open(cache_hash_path, "w") as f:
        f.write(current_hash)
    
    return index


