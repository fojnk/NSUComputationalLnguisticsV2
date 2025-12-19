"""
Модуль для работы с LLM (языковыми моделями) в RAG-системе.

Поддерживает три режима:
1. Ollama (рекомендуется) - локальные модели через Ollama
2. Локальные модели через transformers (Llama-3.1-8B-Instruct и др.)
3. API (Yandex GPT, OpenAI, Deepseek)

Настройка через переменные окружения:
- RAG_LLM_MODE: "ollama", "local" или "api" (по умолчанию "ollama")
- RAG_LLM_MODEL: имя модели (для ollama: "llama3.2", "qwen2.5", "saiga3" и др.)
- RAG_LLM_API: "yandex", "openai", "deepseek" (для режима API)
- OLLAMA_BASE_URL: URL Ollama сервера (по умолчанию "http://localhost:11434")
- YANDEX_API_KEY: API ключ для Yandex GPT
- OPENAI_API_KEY: API ключ для OpenAI
- DEEPSEEK_API_KEY: API ключ для Deepseek
"""

import os
from typing import Optional

# Переменные окружения для настройки
LLM_MODE = os.getenv("RAG_LLM_MODE", "ollama")  # "ollama", "local" или "api"
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "llama3.2")  # для ollama: llama3.2, qwen2.5, saiga3 и др.
LLM_API = os.getenv("RAG_LLM_API", "yandex")  # "yandex", "openai", "deepseek"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

_llm = None
_tokenizer = None


def get_llm_local(model_name: str = None):
    """Загружает локальную модель через transformers."""
    global _llm, _tokenizer
    if _llm is None:
        model_name = model_name or LLM_MODEL
        print(f"[LLM] Загружаем локальную модель: {model_name}")
        print("[LLM] Это может занять несколько минут при первом запуске...")
        
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
            
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",  # автоматически выберет GPU/CPU
                torch_dtype="auto"
            )
            
            _tokenizer = tokenizer
            _llm = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
            )
            print("[LLM] Модель загружена успешно")
        except Exception as e:
            print(f"[LLM] Ошибка загрузки модели: {e}")
            print("[LLM] Попробуйте использовать API режим (RAG_LLM_MODE=api)")
            raise
    return _llm


def _ask_ollama(prompt: str, model_name: str = None) -> str:
    """Генерация через Ollama API (локально)."""
    import requests
    import json
    
    model_name = model_name or LLM_MODEL
    base_url = OLLAMA_BASE_URL
    
    url = f"{base_url}/api/generate"
    
    data = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": 1000,  # максимальное количество токенов
        }
    }
    
    try:
        response = requests.post(url, json=data, timeout=120)
        response.raise_for_status()
        result = response.json()
        return result.get("response", "").strip()
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            f"Не удалось подключиться к Ollama на {base_url}. "
            "Убедитесь, что Ollama запущен: ollama serve"
        )
    except Exception as e:
        raise RuntimeError(f"Ошибка при обращении к Ollama: {e}")


def ask_llm_api(question: str, texts: list, api_type: str = None) -> str:
    """Генерирует ответ через API (Yandex GPT, OpenAI, Deepseek)."""
    api_type = api_type or LLM_API
    
    texts_short = [t[:500] for t in texts]
    prompt = (
        "Ты — помощник для ответов на вопросы по тексту. "
        "Ответ должен базироваться только на предоставленной информации.\n\n"
        "ВАЖНО: Если в вопросе упоминается конкретная сущность (персонаж, объект, понятие), "
        "сначала найди информацию об этой сущности в тексте. "
        "Используй данные только из той части текста, которая описывает упомянутую в вопросе сущность. "
        "Не смешивай информацию о разных сущностях.\n\n"
        "ОСОБОЕ ВНИМАНИЕ: В тексте могут встречаться свойства в формате 'UUID: значение' (например, 'a6b64c65-...: слизь'). "
        "Такие строки означают, что у сущности есть свойство со значением. "
        "Если вопрос о свойстве (например, 'к какой расе', 'какой жанр'), ищи такие строки и используй значение после двоеточия.\n\n"
        "Если вопрос о классе или категории (например, 'какие произведения', 'какие персонажи'), "
        "найди все узлы, которые содержат поле 'Класс: <название класса>' в тексте. "
        "Перечисли только конкретные экземпляры этого класса (их названия из поля 'Название:').\n\n"
        f"Вопрос: {question}\n\n"
        "Текст:\n" + "\n\n".join(texts_short) + "\n\n"
        "Ответ:"
    )
    
    if api_type == "yandex":
        return _ask_yandex_gpt(prompt)
    elif api_type == "openai":
        return _ask_openai(prompt)
    elif api_type == "deepseek":
        return _ask_deepseek(prompt)
    else:
        raise ValueError(f"Неизвестный тип API: {api_type}")


def _ask_yandex_gpt(prompt: str) -> str:
    """Генерация через Yandex GPT API."""
    import requests
    import json
    
    api_key = os.getenv("YANDEX_API_KEY")
    if not api_key:
        raise ValueError("Не указан YANDEX_API_KEY в переменных окружения")
    
    folder_id = os.getenv("YANDEX_FOLDER_ID", "")
    
    url = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
    headers = {
        "Authorization": f"Api-Key {api_key}",
        "Content-Type": "application/json"
    }
    
    data = {
        "modelUri": f"gpt://{folder_id}/yandexgpt/latest" if folder_id else "gpt://yandexgpt/latest",
        "completionOptions": {
            "stream": False,
            "temperature": 0.2,
            "maxTokens": 1000
        },
        "messages": [
            {
                "role": "user",
                "text": prompt
            }
        ]
    }
    
    response = requests.post(url, headers=headers, json=data)
    response.raise_for_status()
    result = response.json()
    
    return result["result"]["alternatives"][0]["message"]["text"]


def _ask_openai(prompt: str) -> str:
    """Генерация через OpenAI API."""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("Установите openai: pip install openai")
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Не указан OPENAI_API_KEY в переменных окружения")
    
    client = OpenAI(api_key=api_key)
    
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "Ты — помощник для ответов на вопросы по тексту."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        max_tokens=1000
    )
    
    return response.choices[0].message.content


def _ask_deepseek(prompt: str) -> str:
    """Генерация через Deepseek API."""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("Установите openai: pip install openai")
    
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("Не указан DEEPSEEK_API_KEY в переменных окружения")
    
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "Ты — помощник для ответов на вопросы по тексту."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        max_tokens=1000
    )
    
    return response.choices[0].message.content


def truncate_prompt_to_tokens(prompt: str, tokenizer, max_tokens: int = 900) -> str:
    """Обрезает промпт до максимального количества токенов."""
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    if len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]
    return tokenizer.decode(tokens)


def ask_llm(question: str, texts: list) -> str:
    """
    Главная функция для генерации ответа LLM.
    
    Поддерживает три режима:
    - ollama: локальная модель через Ollama (рекомендуется)
    - local: локальная модель через transformers
    - api: внешний API (Yandex GPT, OpenAI, Deepseek)
    """
    texts_short = [t[:500] for t in texts]
    
    prompt = (
        "Ты — помощник для ответов на вопросы по тексту. "
        "Ответ должен базироваться только на предоставленной информации.\n\n"
        "ВАЖНО: Если в вопросе упоминается конкретная сущность (персонаж, объект, понятие), "
        "сначала найди информацию об этой сущности в тексте. "
        "Используй данные только из той части текста, которая описывает упомянутую в вопросе сущность. "
        "Не смешивай информацию о разных сущностях.\n\n"
        "ОСОБОЕ ВНИМАНИЕ: В тексте могут встречаться свойства в формате 'UUID: значение' (например, 'a6b64c65-...: слизь'). "
        "Такие строки означают, что у сущности есть свойство со значением. "
        "Если вопрос о свойстве (например, 'к какой расе', 'какой жанр'), ищи такие строки и используй значение после двоеточия.\n\n"
        "Если вопрос о классе или категории (например, 'какие произведения', 'какие персонажи'), "
        "найди все узлы, которые содержат поле 'Класс: <название класса>' в тексте. "
        "Перечисли только конкретные экземпляры этого класса (их названия из поля 'Название:').\n\n"
        f"Вопрос: {question}\n\n"
        "Текст:\n" + "\n\n".join(texts_short) + "\n\n"
        "Ответ:"
    )
    
    if LLM_MODE == "ollama":
        return _ask_ollama(prompt, LLM_MODEL)
    elif LLM_MODE == "api":
        return ask_llm_api(question, texts_short)
    else:
        # Локальный режим через transformers
        llm = get_llm_local()
        tokenizer = _tokenizer
        
        prompt_truncated = truncate_prompt_to_tokens(
            prompt,
            tokenizer,
            max_tokens=900,  # запас под генерацию
        )
        
        out = llm(
            prompt_truncated,
            max_new_tokens=200,
            temperature=0.2,
            do_sample=True,
            repetition_penalty=1.1,
        )
        
        # Извлекаем только сгенерированную часть (без исходного промпта)
        generated_text = out[0]["generated_text"]
        if prompt_truncated in generated_text:
            generated_text = generated_text[len(prompt_truncated):].strip()
        
        return generated_text


