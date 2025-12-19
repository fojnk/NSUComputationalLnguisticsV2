import json


def _find_edges_recursive(obj):
    """
    Backward-compat helper for older graph exports where edges are nested
    objects with {"type": "mainEdge"}.
    """
    edges = []
    if isinstance(obj, dict):
        if obj.get("type") == "mainEdge":
            edges.append(obj)
        for v in obj.values():
            edges.extend(_find_edges_recursive(v))
    elif isinstance(obj, list):
        for item in obj:
            edges.extend(_find_edges_recursive(item))
    return edges


def load_ontology(path):
    """
    Loads an ontology graph exported from the platform.

    Known formats:
    - {"nodes": [...], "arcs": [...]} (current export)
    - nested edge objects where edge dict has {"type": "mainEdge"} (older export)
    """
    with open(path, encoding="utf-8") as f:
        g = json.load(f)

    nodes = g.get("nodes", [])

    # current export uses "arcs"
    if "arcs" in g and isinstance(g["arcs"], list):
        edges = g["arcs"]
    else:
        edges = _find_edges_recursive(g)

    print(f"Узлов: {len(nodes)}, связей: {len(edges)}")
    return nodes, edges


