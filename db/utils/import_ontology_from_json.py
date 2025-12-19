"""
Скрипт для импорта онтологии из graph.json в Neo4j базу данных.
"""

import json
import sys
import os

# Добавляем путь к проекту
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from db.api.Neo4jRepository import Neo4jRepository
from core.settings import DB_URI, DB_USER, DB_PASSWORD
from rag.ontology_loader import load_ontology


def import_ontology_to_neo4j(json_path: str):
    """
    Импортирует онтологию из JSON файла в Neo4j.
    
    Args:
        json_path: путь к файлу graph.json
    """
    print(f"Загружаем онтологию из {json_path}...")
    nodes, edges = load_ontology(json_path)
    
    print(f"Найдено узлов: {len(nodes)}, связей: {len(edges)}")
    
    # Подключаемся к Neo4j
    print("\nПодключаемся к Neo4j...")
    neo_repo = Neo4jRepository(DB_URI, DB_USER, DB_PASSWORD)
    
    if not neo_repo._driver:
        print("Ошибка: Не удалось подключиться к Neo4j")
        return
    
    try:
        # Очищаем базу данных (опционально)
        print("\nОчищаем базу данных...")
        with neo_repo._driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        print("База данных очищена")
        
        # Создаем маппинг URI -> Neo4j node для быстрого поиска
        uri_to_node = {}
        
        # Импортируем узлы
        print(f"\nИмпортируем {len(nodes)} узлов...")
        for i, node in enumerate(nodes):
            if (i + 1) % 100 == 0:
                print(f"  Обработано {i + 1}/{len(nodes)} узлов...")
            
            node_id = node.get("id")
            data = node.get("data", {})
            labels = data.get("labels", [])
            params_values = data.get("params_values", {})
            
            # Извлекаем URI
            uri = params_values.get("uri") or node_id
            
            # Преобразуем labels в список строк (убираем полные URI, оставляем короткие имена)
            neo4j_labels = []
            for label in labels:
                if isinstance(label, str):
                    # Извлекаем короткое имя из URI
                    if "#" in label:
                        short_name = label.split("#")[-1]
                    elif "/" in label:
                        short_name = label.rstrip("/").split("/")[-1]
                    else:
                        short_name = label
                    neo4j_labels.append(short_name)
            
            # Если нет labels, используем "Node"
            if not neo4j_labels:
                neo4j_labels = ["Node"]
            
            # Создаем свойства узла
            properties = {}
            for key, value in params_values.items():
                # Пропускаем служебные поля
                if key in ["uri", "ontology_uri"]:
                    continue
                # Обрабатываем массивы
                if isinstance(value, list):
                    if len(value) > 0:
                        # Берем первый элемент или объединяем
                        properties[key] = value[0] if len(value) == 1 else str(value)
                else:
                    properties[key] = value
            
            # Добавляем URI
            properties["uri"] = uri
            
            # Создаем узел в Neo4j
            try:
                neo4j_node = neo_repo.create_node(neo4j_labels, properties)
                if neo4j_node:
                    uri_to_node[uri] = neo4j_node
            except Exception as e:
                print(f"  Ошибка при создании узла {uri}: {e}")
                continue
        
        print(f"Импортировано узлов: {len(uri_to_node)}")
        
        # Импортируем связи
        print(f"\nИмпортируем {len(edges)} связей...")
        imported_edges = 0
        for i, edge in enumerate(edges):
            if (i + 1) % 100 == 0:
                print(f"  Обработано {i + 1}/{len(edges)} связей...")
            
            # Получаем source и target
            source_id = edge.get("source") or edge.get("from")
            target_id = edge.get("target") or edge.get("to")
            
            if not source_id or not target_id:
                continue
            
            # Получаем тип связи
            rel_type = edge.get("label") or edge.get("type") or "RELATED_TO"
            
            # Если это URI, ищем в маппинге
            source_node = uri_to_node.get(source_id)
            target_node = uri_to_node.get(target_id)
            
            if not source_node or not target_node:
                # Пытаемся найти по URI в базе
                source_node = neo_repo.get_node_by_uri(source_id)
                target_node = neo_repo.get_node_by_uri(target_id)
            
            if not source_node or not target_node:
                continue
            
            # Создаем связь
            try:
                source_uri = source_node.get("uri")
                target_uri = target_node.get("uri")
                
                if source_uri and target_uri:
                    neo_repo.create_arc(source_uri, target_uri, rel_type)
                    imported_edges += 1
            except Exception as e:
                print(f"  Ошибка при создании связи {source_id} -> {target_id}: {e}")
                continue
        
        print(f"Импортировано связей: {imported_edges}")
        
        print("\n✓ Импорт завершен успешно!")
        
    except Exception as e:
        print(f"\n✗ Ошибка при импорте: {e}")
        import traceback
        traceback.print_exc()
    finally:
        neo_repo.close()


if __name__ == "__main__":
    # Путь к graph.json
    json_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        "example",
        "graph.json"
    )
    
    if not os.path.exists(json_path):
        print(f"Ошибка: Файл {json_path} не найден")
        sys.exit(1)
    
    import_ontology_to_neo4j(json_path)

