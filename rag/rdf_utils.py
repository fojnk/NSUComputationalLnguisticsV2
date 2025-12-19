def extract_label(params_values: dict):
    labels = params_values.get(
        "http://www.w3.org/2000/01/rdf-schema#label",
        [],
    )
    for l in labels:
        if l.endswith("@ru"):
            return l.replace("@ru", "")
    return labels[0].replace("@en", "") if labels else None


def extract_comment(params_values: dict):
    return params_values.get(
        "http://www.w3.org/2000/01/rdf-schema#comment"
    )


def short_name(uri: str) -> str:
    """
    Convert a URI into a readable fallback name.
    """
    if not uri or not isinstance(uri, str):
        return ""
    # drop trailing language markers etc.
    base = uri
    if "#" in base:
        base = base.rsplit("#", 1)[-1]
    if "/" in base:
        base = base.rstrip("/").rsplit("/", 1)[-1]
    return base


def normalize_literal(value):
    """
    Normalize a literal like 'Имя@ru' -> 'Имя'. Keeps numbers as-is.
    """
    if isinstance(value, str):
        if value.endswith("@ru") or value.endswith("@en"):
            return value[:-3]
        return value
    return value


