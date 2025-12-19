from .search import search
from .llm import ask_llm


def _find_class_instances(class_name: str, index, top_k: int = 10):
    """
    Находит все экземпляры указанного класса в индексе.
    Ищет узлы с полем "Класс: <class_name>" или содержащие класс в тексте.
    """
    results = []
    class_lower = class_name.lower()
    
    for i, meta in enumerate(index["meta"]):
        text = meta["text"]
        # Ищем "Класс: <class_name>" в тексте
        if "Класс:" in text:
            lines = text.split("\n")
            for line in lines:
                if line.startswith("Класс:") and class_lower in line.lower():
                    # Найдено совпадение класса, добавляем с высоким приоритетом
                    results.append((1.0, meta))
                    break
    
    # Сортируем по убыванию score и берем топ
    results.sort(key=lambda x: x[0], reverse=True)
    return results[:top_k]


def rag_answer(question: str, index, n=5, m=3):
    # Фаза 2
    first = search(question, index, top_k=n)
    texts_n = [item[1]["text"] for item in first]
    
    # Если вопрос о классе (например, "какие произведения", "какие персонажи"), 
    # также ищем все экземпляры этого класса
    question_lower = question.lower()
    class_keywords = {
        "произведение": "Произведение",
        "произведения": "Произведение",
        "персонаж": "Персонаж",
        "персонажи": "Персонаж",
        "персонажа": "Персонаж",
        "жанр": "Жанр",
        "жанры": "Жанр",
        "тег": "Тег",
        "теги": "Тег",
        "раса": "Раса",
        "расы": "Раса",
        "глава": "Глава",
        "главы": "Глава",
    }
    
    # Проверяем, упоминается ли класс в вопросе
    found_class = None
    for keyword, class_name in class_keywords.items():
        if keyword in question_lower:
            found_class = class_name
            break
    
    # Если найден класс, добавляем его экземпляры
    if found_class:
        print(f"→ Найден класс '{found_class}', ищем экземпляры...")
        class_instances = _find_class_instances(found_class, index, top_k=10)
        for score, meta in class_instances:
            # Добавляем только уникальные тексты
            if meta["text"] not in texts_n:
                texts_n.append(meta["text"])
        print(f"✓ Найдено {len([t for t in texts_n if 'Класс: ' + found_class in t])} экземпляров класса '{found_class}'")

    print("→ LLM: первый ответ")
    draft_answer = ask_llm(question, texts_n)
    print("✓ Первый ответ получен")

    # Фаза 3
    # По требованиям используем эмбеддинг ответа LLM (а не краткое summary).
    second = search(draft_answer, index, top_k=m)
    texts_m = [item[1]["text"] for item in second]

    all_texts = {t for t in texts_n + texts_m}

    print("→ LLM: финальный ответ")
    final_answer = ask_llm(question, list(all_texts))
    print("✓ Финальный ответ получен")

    return final_answer


