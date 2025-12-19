"""
Пример использования RAG-системы в интерактивном режиме.

Перед запуском настройте LLM (см. RAG_QUICKSTART.md):
- Для Ollama (рекомендуется): установите RAG_LLM_MODE=ollama и RAG_LLM_MODEL=llama3.2
- Для API: установите RAG_LLM_MODE=api и API ключи
- Для локальной модели через transformers: установите RAG_LLM_MODE=local

По умолчанию используется Ollama с моделью llama3.2.

Эмбеддинги вычисляются один раз и сохраняются в кэш.
При последующих запусках индекс загружается из кэша (если онтология не изменилась).
"""

import os
import sys

# Добавляем корень проекта в путь
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Загружаем .env файл если есть
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv не обязателен

from rag.index_ontology import get_or_build_index
from rag.rag_pipeline import rag_answer

# Путь к онтологии
ONTOLOGY_PATH = "graph.json"
INDEX_CACHE_PATH = "graph.json.index"

print("=" * 60)
print("RAG система - интерактивный режим")
print("=" * 60)

# Загружаем или строим индекс (с кэшированием)
print("\n1) Подготовка индекса...")
index = get_or_build_index(ONTOLOGY_PATH, INDEX_CACHE_PATH)
print(f"   Индекс готов: {len(index['meta'])} документов\n")

print("=" * 60)
print("Готов к вопросам! Введите вопрос или 'quit' для выхода")
print("=" * 60)

# Интерактивный цикл
while True:
    try:
        question = input("\n❓ Ваш вопрос: ").strip()
        
        if not question:
            continue
        
        if question.lower() in ['quit', 'exit', 'q', 'выход']:
            print("\n👋 До свидания!")
            break
        
        print("\n🔍 Ищу информацию...")
        answer = rag_answer(question, index)
        
        print("\n💬 Ответ:")
        print("-" * 60)
        print(answer)
        print("-" * 60)
        
    except KeyboardInterrupt:
        print("\n\n👋 До свидания!")
        break
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()


