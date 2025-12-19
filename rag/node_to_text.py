from .rdf_utils import extract_comment, extract_label, normalize_literal, short_name


def node_to_text(node, edges, nodes_by_uri):
    data = node.get("data", {})
    params = data.get("params_values", {})

    label = extract_label(params)
    comment = extract_comment(params)

    lines = []

    if label:
        lines.append(f"Название: {label}")

    if comment:
        lines.append(f"Описание: {comment}")

    # Build a property URI -> human label map from ontology nodes (DatatypeProperty/ObjectProperty).
    # Also map any node ID to its label (for relationship properties)
    property_label_by_uri = {}
    node_label_by_uri = {}  # Map any node ID to its label for relationships
    for n in nodes_by_uri.values():
        d = n.get("data", {})
        labels = d.get("labels", []) or []
        node_id = n.get("id")
        pv = d.get("params_values", {}) or {}
        node_label = extract_label(pv)
        
        # Map node ID to label
        if node_label:
            node_label_by_uri[node_id] = node_label
            # Также мапим URI из params_values к label (для связей)
            uri_from_params = pv.get("uri")
            if uri_from_params and uri_from_params != node_id:
                node_label_by_uri[uri_from_params] = node_label
        
        # Map property URIs to labels
        if any(
            l in ("http://www.w3.org/2002/07/owl#DatatypeProperty", "http://www.w3.org/2002/07/owl#ObjectProperty")
            for l in labels
        ):
            uri = pv.get("uri") or d.get("uri") or node_id
            if uri:
                property_label_by_uri[uri] = node_label or short_name(uri)
    
    # Build a reverse lookup: entity label -> class types, to help infer property names
    # For example, if "слизь" is an entity with type "Раса", then property with value "слизь" is likely "Раса"
    entity_classes = {}
    race_class_id = None
    # First, find "Раса" class ID
    for race_node in nodes_by_uri.values():
        race_pv = race_node.get("data", {}).get("params_values", {})
        race_label = extract_label(race_pv)
        if race_label and "раса" in race_label.lower():
            race_class_id = race_node.get("id")
            break
    
    # Then, map entity labels to their class
    for n in nodes_by_uri.values():
        d = n.get("data", {})
        label = extract_label(d.get("params_values", {}))
        if label:
            labels_list = d.get("labels", [])
            # Check if this entity has Раса in its types
            if race_class_id and race_class_id in labels_list:
                entity_classes[label.lower()] = "Раса"

    # Attributes / literal properties from params_values
    skip = {
        "http://www.w3.org/2000/01/rdf-schema#label",
        "http://www.w3.org/2000/01/rdf-schema#comment",
        "uri",
    }
    for prop_uri, value in params.items():
        if prop_uri in skip:
            continue

        field_name = property_label_by_uri.get(prop_uri)
        
        # If property name not found, try to infer from value
        if not field_name:
            v = normalize_literal(value)
            if isinstance(v, str):
                v_lower = v.lower()
                # Check if value matches an entity label that is a race
                if v_lower in entity_classes:
                    field_name = entity_classes[v_lower]
                else:
                    field_name = short_name(prop_uri)
            else:
                field_name = short_name(prop_uri)
        
        if not field_name:
            continue

        if isinstance(value, list):
            vals = [normalize_literal(v) for v in value]
            vals = [v for v in vals if v not in (None, "", [])]
            if not vals:
                continue
            # prefer ru-literals if present (already normalized)
            lines.append(f"{field_name}: {', '.join(map(str, vals))}")
        else:
            v = normalize_literal(value)
            if v in (None, ""):
                continue
            lines.append(f"{field_name}: {v}")

    # Типы (Class / NamedIndividual)
    types = [
        l.split("#")[-1]
        for l in data.get("labels", [])
        if "owl#" in l
    ]
    if types:
        lines.append(f"Тип: {', '.join(types)}")

    # Пользовательские классы (instanceOf relationships)
    # Создаем маппинг ID класса -> название класса
    class_id_to_name = {}
    for n in nodes_by_uri.values():
        d = n.get("data", {})
        labels_list = d.get("labels", [])
        # Проверяем, является ли узел классом (owl#Class)
        if "http://www.w3.org/2002/07/owl#Class" in labels_list:
            class_id = n.get("id")
            class_label = extract_label(d.get("params_values", {}))
            if class_label:
                class_id_to_name[class_id] = class_label
    
    # Проверяем, к каким пользовательским классам принадлежит узел
    node_labels = data.get("labels", [])
    user_classes = []
    for label_id in node_labels:
        if label_id in class_id_to_name:
            user_classes.append(class_id_to_name[label_id])
    
    if user_classes:
        lines.append(f"Класс: {', '.join(user_classes)}")

    # Связи (исходящие и входящие)
    node_id = node.get("id")
    processed_relations = set()  # Чтобы избежать дубликатов
    
    def process_edge(e, is_outgoing=True):
        """Обрабатывает одну связь (исходящую или входящую)"""
        # support both edge formats: {from,to,label,type} and arcs {source,target,data:{uri,...}}
        src = e.get("from") if "from" in e else e.get("source")
        dst = e.get("to") if "to" in e else e.get("target")
        
        # Проверяем, относится ли связь к нашему узлу
        if is_outgoing:
            if src != node_id:
                return
            other_node = nodes_by_uri.get(dst)
        else:
            if dst != node_id:
                return
            other_node = nodes_by_uri.get(src)
        
        if not other_node:
            return
        
        # relation name from edge data
        rel_uri = None
        rel = None
        if "data" in e and isinstance(e["data"], dict):
            rel_uri = e["data"].get("uri")
        
        # Пытаемся найти название связи
        # 1. Из property_label_by_uri (если это свойство)
        # 2. Из node_label_by_uri (если URI - это ID узла)
        # 3. Из label/type поля связи
        # 4. Из short_name
        if rel_uri:
            rel = property_label_by_uri.get(rel_uri) or node_label_by_uri.get(rel_uri)
        if not rel:
            rel = e.get("label") or e.get("type")
        if rel_uri and not rel:
            rel = short_name(rel_uri)
        if not rel:
            return
        
        # Filter schema edges like rdfs:domain/range, rdf:type
        if rel_uri in (
            "http://www.w3.org/2000/01/rdf-schema#domain",
            "http://www.w3.org/2000/01/rdf-schema#range",
            "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
        ):
            return
        
        other_label = extract_label(
            other_node.get("data", {}).get("params_values", {})
        )
        if not other_label:
            return
        
        # Filter edges to classes - we already show class membership via "Класс:" field
        other_labels_list = other_node.get("data", {}).get("labels", [])
        if "http://www.w3.org/2002/07/owl#Class" in other_labels_list:
            return
        
        # Формируем строку связи
        if is_outgoing:
            # Исходящая: "Связь: Целевой_объект"
            relation_str = f"{rel}: {other_label}"
        else:
            # Входящая: "Связан_через_Связь: Исходный_объект"
            relation_str = f"{other_label} ({rel})"
        
        # Избегаем дубликатов
        if relation_str not in processed_relations:
            processed_relations.add(relation_str)
            lines.append(relation_str)
    
    # Обрабатываем исходящие связи
    for e in edges:
        process_edge(e, is_outgoing=True)
    
    # Обрабатываем входящие связи
    for e in edges:
        process_edge(e, is_outgoing=False)

    return "\n".join(lines)


