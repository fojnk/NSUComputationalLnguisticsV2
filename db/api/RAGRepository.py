"""
RAG Repository для интеграции RAG системы с Django приложением.

Использует OntologyRepository для получения данных из Neo4j
и преобразует их в формат, совместимый с RAG системой.
"""

import os
import pickle
import hashlib
import numpy as np
from typing import Dict, List, Optional

from .OntologyRepository import OntologyRepository
from .Neo4jRepository import Neo4jRepository


class RAGRepository:
    """
    Репозиторий для работы с RAG системой, интегрированный с Django приложением.
    """

    def __init__(self, uri_or_repo, user=None, password=None):
        """
        Инициализация RAG репозитория.
        
        Может принимать:
        - Neo4jRepository: готовый экземпляр репозитория
        - (uri, user, password): параметры подключения для создания нового репозитория
        
        Args:
            uri_or_repo: URI строку или экземпляр Neo4jRepository
            user: имя пользователя (если передан URI)
            password: пароль (если передан URI)
        """
        if isinstance(uri_or_repo, Neo4jRepository):
            self.neo_repo = uri_or_repo
            self._owns_repo = False
        else:
            # Создаем новый репозиторий
            self.neo_repo = Neo4jRepository(uri_or_repo, user, password)
            self._owns_repo = True
        self._index_cache = None
        self._index_cache_path = None
    
    def close(self):
        """Закрывает соединение с базой данных, если репозиторий был создан здесь."""
        if self._owns_repo and self.neo_repo:
            self.neo_repo.close()

    def _convert_neo4j_to_rag_format(self, neo4j_nodes: List[Dict]) -> tuple:
        """
        Преобразует формат данных из Neo4j в формат, совместимый с RAG системой.
        
        Args:
            neo4j_nodes: Список узлов из Neo4j в формате {id, uri, labels, properties, arcs}
            
        Returns:
            tuple: (nodes, edges) в формате для RAG
        """
        nodes = []
        edges = []
        nodes_by_uri = {}
        
        # Преобразуем узлы Neo4j в формат RAG
        for neo_node in neo4j_nodes:
            node_id = neo_node.get("id") or neo_node.get("uri")
            node_uri = neo_node.get("uri")
            
            # Обрабатываем свойства - преобразуем строковые представления массивов
            properties = {}
            for key, value in neo_node.get("properties", {}).items():
                # Если значение - строка, которая выглядит как массив, парсим её
                if isinstance(value, str):
                    # Проверяем, является ли это строковым представлением массива
                    stripped = value.strip()
                    if stripped.startswith('[') and stripped.endswith(']'):
                        try:
                            import ast
                            # Пробуем ast.literal_eval для Python-подобных массивов
                            parsed = ast.literal_eval(stripped)
                            if isinstance(parsed, list):
                                value = parsed
                        except:
                            try:
                                import json
                                # Пробуем распарсить как JSON
                                parsed = json.loads(stripped)
                                if isinstance(parsed, list):
                                    value = parsed
                            except:
                                # Если не получилось, оставляем как есть
                                pass
                # Если значение - массив, оставляем как есть (node_to_text обработает)
                properties[key] = value
            
            # Формируем узел в формате RAG
            rag_node = {
                "id": str(node_id),  # node_to_text ожидает строку
                "data": {
                    "labels": neo_node.get("labels", []),
                    "params_values": {
                        **properties,
                        "uri": node_uri,
                    }
                }
            }
            nodes.append(rag_node)
            # Используем id для поиска (как в node_to_text)
            nodes_by_uri[str(node_id)] = rag_node
            # Также добавляем по URI для совместимости
            if node_uri:
                nodes_by_uri[node_uri] = rag_node
            
            # Преобразуем связи (arcs) в формат RAG
            for arc in neo_node.get("arcs", []):
                # node_to_text использует "from"/"to" или "source"/"target"
                # и ожидает id узлов, а не URI
                from_id = str(neo_node.get("id") or neo_node.get("uri"))
                to_uri = arc.get("node_uri_to")
                # Находим id целевого узла по URI
                to_id = None
                for n in neo4j_nodes:
                    if n.get("uri") == to_uri:
                        to_id = str(n.get("id") or n.get("uri"))
                        break
                
                if not to_id:
                    to_id = str(to_uri) if to_uri else None
                
                if to_id:
                    edge = {
                        "from": from_id,
                        "to": to_id,
                        "source": from_id,
                        "target": to_id,
                        "label": arc.get("uri"),  # тип связи
                        "type": arc.get("uri"),
                        "data": {
                            "uri": arc.get("uri")
                        }
                    }
                    edges.append(edge)
        
        return nodes, edges

    def get_ontology_for_rag(self) -> tuple:
        """
        Получает онтологию из Neo4j и преобразует в формат для RAG.
        
        Returns:
            tuple: (nodes, edges) в формате для RAG
        """
        # Получаем все узлы и связи из Neo4j
        neo4j_nodes = self.neo_repo.get_all_nodes_and_arcs()
        
        # Преобразуем в формат RAG
        nodes, edges = self._convert_neo4j_to_rag_format(neo4j_nodes)
        
        return nodes, edges

    def get_index_cache_path(self) -> str:
        """
        Возвращает путь к файлу кэша индекса.
        
        Returns:
            str: путь к файлу кэша
        """
        if self._index_cache_path is None:
            # Используем директорию проекта для кэша
            # Путь: проект/cache/rag_index.pkl
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            cache_dir = os.path.join(project_root, "cache")
            os.makedirs(cache_dir, exist_ok=True)
            self._index_cache_path = os.path.join(cache_dir, "rag_index.pkl")
        return self._index_cache_path

    def _get_ontology_hash(self) -> str:
        """
        Вычисляет хеш текущей онтологии для проверки изменений.
        
        Returns:
            str: MD5 хеш онтологии
        """
        nodes, edges = self.get_ontology_for_rag()
        # Создаем строковое представление для хеширования
        ontology_str = f"{len(nodes)}:{len(edges)}"
        # Добавляем URI всех узлов для более точного хеширования
        for node in nodes[:100]:  # Ограничиваем для производительности
            ontology_str += node.get("id", "")
        return hashlib.md5(ontology_str.encode()).hexdigest()

    def get_or_build_index(self, force_rebuild: bool = False):
        """
        Получает индекс из кэша или строит новый.
        
        Args:
            force_rebuild: Если True, пересобирает индекс даже если кэш существует
            
        Returns:
            dict: Индекс с ключами 'vectors' и 'meta'
        """
        from rag.node_to_text import node_to_text
        from rag.embeddings import embed
        
        cache_path = self.get_index_cache_path()
        hash_path = cache_path + ".hash"
        
        # Проверяем кэш
        if not force_rebuild and os.path.exists(cache_path) and os.path.exists(hash_path):
            try:
                with open(hash_path, "r") as f:
                    cached_hash = f.read().strip()
                
                current_hash = self._get_ontology_hash()
                
                if cached_hash == current_hash:
                    print(f"Загружаем индекс из кэша: {cache_path}")
                    with open(cache_path, "rb") as f:
                        return pickle.load(f)
                else:
                    print("Онтология изменилась, пересчитываем индекс...")
            except Exception as e:
                print(f"Ошибка при проверке кэша: {e}, пересчитываем индекс...")
        
        # Строим новый индекс
        print("Строим индекс (эмбеддинги)...")
        nodes, edges = self.get_ontology_for_rag()
        print(f"Узлов: {len(nodes)}, связей: {len(edges)}")
        
        # Проверка на пустые данные
        if len(nodes) == 0:
            print("Предупреждение: Онтология пуста, создаем пустой индекс")
            # Получаем размерность эмбеддинга из модели
            from rag.embeddings import get_model
            model = get_model()
            embedding_dim = model.get_sentence_embedding_dimension()
            return {
                "vectors": np.array([]).reshape(0, embedding_dim),
                "meta": [],
            }
        
        # Строим индекс используя функции из RAG
        nodes_by_uri = {n["id"]: n for n in nodes if "id" in n}
        
        texts = []
        meta = []
        
        for node in nodes:
            text = node_to_text(node, edges, nodes_by_uri)
            if not text.strip():
                continue
            
            texts.append(text)
            meta.append({
                "node_id": node.get("id"),
                "text": text,
            })
        
        # Проверка на пустые тексты
        if len(texts) == 0:
            print("Предупреждение: Не удалось создать тексты из узлов, создаем пустой индекс")
            # Получаем размерность эмбеддинга из модели
            from rag.embeddings import get_model
            model = get_model()
            embedding_dim = model.get_sentence_embedding_dimension()
            return {
                "vectors": np.array([]).reshape(0, embedding_dim),
                "meta": [],
            }
        
        vectors = embed(texts)
        
        index = {
            "vectors": vectors,
            "meta": meta,
        }
        
        # Сохраняем индекс и хеш
        print(f"Сохраняем индекс в кэш: {cache_path}")
        with open(cache_path, "wb") as f:
            pickle.dump(index, f)
        
        current_hash = self._get_ontology_hash()
        with open(hash_path, "w") as f:
            f.write(current_hash)
        
        return index

    def ask_question(self, question: str, n: int = 5, m: int = 3) -> str:
        """
        Отвечает на вопрос используя RAG систему.
        
        Args:
            question: Вопрос пользователя
            n: Количество документов для первого поиска
            m: Количество документов для второго поиска
            
        Returns:
            str: Ответ на вопрос
        """
        from rag.rag_pipeline import rag_answer
        import numpy as np
        
        # Получаем или строим индекс
        index = self.get_or_build_index()
        
        # Проверка на пустой индекс
        if not index or len(index.get("meta", [])) == 0:
            return "Извините, онтология пуста. Пожалуйста, добавьте данные в онтологию перед использованием RAG системы."
        
        # Используем RAG pipeline для ответа
        answer = rag_answer(question, index, n=n, m=m)
        
        return answer

