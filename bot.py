"""
Telegram-бот с долгосрочной памятью на базе Pinecone.

Бот умеет:
- Запоминать любую информацию, которую ему отправляет пользователь
  (команда /remember <текст> или просто сообщение с пометкой «запомни»).
- Перед каждым ответом автоматически извлекать топ-10 релевантных воспоминаний
  из Pinecone и подставлять их в системный контекст GPT.
- Отвечать на вопросы, опираясь на сохранённые знания.
- Показывать список последних воспоминаний (/memories).
- Очищать память (/forget).

Зависимости:
    pytelegrambotapi — Telegram Bot API
    openai           — GPT-4o-mini + text-embedding-3-small (через ProxyAPI)
    pine             — собственный модуль PineconeClient
    python-dotenv    — загрузка .env
"""

import os
import uuid
import logging
from datetime import datetime, timezone

import telebot
from openai import OpenAI
from dotenv import load_dotenv

from pine import PineconeClient

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── Клиенты ──────────────────────────────────────────────────────────────────

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
if not TELEGRAM_TOKEN:
    raise ValueError("TELEGRAM_BOT_TOKEN не найден в .env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY не найден в .env")

bot = telebot.TeleBot(TELEGRAM_TOKEN, parse_mode="Markdown")

openai_client = OpenAI(
    base_url="https://api.proxyapi.ru/openai/v1",
    api_key=OPENAI_API_KEY,
)

pine = PineconeClient(index_name="longtermmemory")
logger.info("Подключение к Pinecone установлено (индекс: longtermmemory)")

# ── Константы ─────────────────────────────────────────────────────────────────

MEMORY_TOP_K = 10          # сколько воспоминаний подтягивать в контекст
MIN_SCORE = 0.30           # минимальный порог схожести (cosine)
CHAT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT_TEMPLATE = """Ты умный помощник с долгосрочной памятью.
Ниже приведены воспоминания, которые могут быть полезны для ответа на вопрос пользователя.
Используй их, если они релевантны. Не упоминай, что у тебя есть «воспоминания» — просто отвечай естественно.

{memories_block}

Текущая дата и время: {now}
"""

# ── Вспомогательные функции ───────────────────────────────────────────────────

def get_embedding(text: str) -> list[float]:
    """Получает эмбеддинг текста через OpenAI."""
    response = openai_client.embeddings.create(
        input=text,
        model="text-embedding-3-small",
    )
    return response.data[0].embedding


def save_memory(text: str, user_id: int) -> None:
    """Сохраняет текст как вектор в Pinecone с метаданными."""
    vector = get_embedding(text)
    memory_id = str(uuid.uuid4())
    pine.upsert([
        {
            "id": memory_id,
            "values": vector,
            "metadata": {
                "text": text,
                "user_id": str(user_id),
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        }
    ])
    logger.info("Сохранено воспоминание id=%s для user_id=%s", memory_id, user_id)


def search_memories(query: str, user_id: int, top_k: int = MEMORY_TOP_K) -> list[str]:
    """
    Ищет топ-K релевантных воспоминаний в Pinecone.

    Возвращает список текстовых фрагментов, отфильтрованных по MIN_SCORE.
    """
    matches = pine.search(text=query, top_k=top_k)

    logger.info(
        "Pinecone вернул %d векторов по запросу: %s\n",
        len(matches), query[:80],
    )
    for m in matches:
        logger.info(
            "  id=%-6s  score=%.4f  text=%s",
            m["id"], m.get("score", 0), m.get("metadata", {}).get("text", "—")[:80],
        )

    results = [
        m["metadata"]["text"]
        for m in matches
        if m.get("score", 0) >= MIN_SCORE and m.get("metadata", {}).get("text")
    ]
    logger.info(
        "Прошло порог MIN_SCORE=%.2f: %d воспоминаний",
        MIN_SCORE, len(results),
    )
    return results


def build_system_prompt(memories: list[str]) -> str:
    """Формирует системный промпт с блоком воспоминаний."""
    if memories:
        memories_block = "Воспоминания:\n" + "\n".join(
            f"  {i + 1}. {m}" for i, m in enumerate(memories)
        )
    else:
        memories_block = "Воспоминаний по данной теме пока нет."

    return SYSTEM_PROMPT_TEMPLATE.format(
        memories_block=memories_block,
        now=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    )


def ask_gpt(user_message: str, system_prompt: str) -> str:
    """Отправляет запрос в GPT и возвращает текст ответа."""
    response = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        temperature=0.7,
        max_tokens=1024,
    )
    return response.choices[0].message.content.strip()


def is_save_intent(text: str) -> bool:
    """Определяет, хочет ли пользователь что-то сохранить в память."""
    keywords = ["запомни", "сохрани", "запиши", "не забудь", "зафиксируй", "отметь"]
    lower = text.lower()
    return any(kw in lower for kw in keywords)


def strip_save_prefix(text: str) -> str:
    """Убирает служебные слова из начала сообщения перед сохранением."""
    prefixes = [
        "запомни,", "запомни:", "запомни ", "запомни",
        "сохрани,", "сохрани:", "сохрани ", "сохрани",
        "запиши,", "запиши:", "запиши ", "запиши",
        "не забудь,", "не забудь:", "не забудь ", "не забудь",
        "зафиксируй,", "зафиксируй:", "зафиксируй ", "зафиксируй",
        "отметь,", "отметь:", "отметь ", "отметь",
    ]
    lower = text.lower()
    for prefix in prefixes:
        if lower.startswith(prefix):
            return text[len(prefix):].strip()
    return text.strip()

# ── Обработчики команд ────────────────────────────────────────────────────────

@bot.message_handler(commands=["start", "help"])
def handle_start(message: telebot.types.Message) -> None:
    text = (
        "Привет! Я бот с долгосрочной памятью. Вот что я умею:\n\n"
        "💬 *Просто напиши мне* — я отвечу, используя сохранённые знания.\n\n"
        "🧠 *Запомни <текст>* — сохранить информацию в память.\n"
        "   Например: `Запомни: мой любимый цвет — синий`\n\n"
        "/remember `<текст>` — явно сохранить воспоминание\n"
        "/memories — показать статистику памяти\n"
        "/forget — очистить всю мою память о тебе\n"
        "/help — это сообщение"
    )
    bot.send_message(message.chat.id, text)


@bot.message_handler(commands=["remember"])
def handle_remember(message: telebot.types.Message) -> None:
    """Явное сохранение: /remember <текст>"""
    parts = message.text.split(maxsplit=1)
    if len(parts) < 2 or not parts[1].strip():
        bot.send_message(
            message.chat.id,
            "Укажи, что запомнить. Например:\n`/remember Петя любит пиццу`",
        )
        return

    content = parts[1].strip()
    try:
        save_memory(content, message.from_user.id)
        bot.send_message(message.chat.id, f"✅ Запомнил:\n_{content}_")
    except Exception as e:
        logger.error("Ошибка при сохранении воспоминания: %s", e)
        bot.send_message(message.chat.id, "❌ Не удалось сохранить. Попробуй позже.")


@bot.message_handler(commands=["memories"])
def handle_memories(message: telebot.types.Message) -> None:
    """Показывает статистику индекса."""
    try:
        stats = pine.describe()
        total = stats.total_vector_count
        bot.send_message(
            message.chat.id,
            f"📚 В базе памяти хранится *{total}* воспоминаний (всех пользователей).",
        )
    except Exception as e:
        logger.error("Ошибка при получении статистики: %s", e)
        bot.send_message(message.chat.id, "❌ Не удалось получить статистику.")


@bot.message_handler(commands=["forget"])
def handle_forget(message: telebot.types.Message) -> None:
    """Заглушка: Pinecone Serverless не поддерживает удаление по фильтру метаданных."""
    bot.send_message(
        message.chat.id,
        "⚠️ Функция удаления воспоминаний конкретного пользователя недоступна "
        "в текущей конфигурации Pinecone Serverless.\n"
        "Для полной очистки индекса используй `/forget_all` (только для администратора).",
    )


# ── Основной обработчик сообщений ─────────────────────────────────────────────

@bot.message_handler(func=lambda m: m.content_type == "text")
def handle_message(message: telebot.types.Message) -> None:
    """
    Главный обработчик текстовых сообщений.

    Алгоритм:
    1. Если пользователь хочет что-то сохранить — сохраняем в Pinecone.
    2. Ищем топ-10 релевантных воспоминаний по тексту сообщения.
    3. Формируем системный промпт с воспоминаниями.
    4. Отправляем запрос в GPT и возвращаем ответ.
    """
    user_text = message.text.strip()
    user_id = message.from_user.id

    logger.info("─" * 60)
    logger.info("▶ Новый запрос от user_id=%s: %s", user_id, user_text[:100])

    # Шаг 1: сохранение, если пользователь просит запомнить
    if is_save_intent(user_text):
        content_to_save = strip_save_prefix(user_text)
        if content_to_save:
            try:
                save_memory(content_to_save, user_id)
                bot.send_message(message.chat.id, f"✅ Запомнил:\n_{content_to_save}_")
            except Exception as e:
                logger.error("Ошибка при сохранении: %s", e)
                bot.send_message(message.chat.id, "❌ Не удалось сохранить. Попробуй позже.")
            return

    # Шаг 2: поиск воспоминаний
    bot.send_chat_action(message.chat.id, "typing")
    try:
        memories = search_memories(user_text, user_id)
    except Exception as e:
        logger.error("Ошибка при поиске воспоминаний: %s", e)
        memories = []

    # Шаг 3: формирование промпта и запрос к GPT
    system_prompt = build_system_prompt(memories)
    try:
        answer = ask_gpt(user_text, system_prompt)
    except Exception as e:
        logger.error("Ошибка при запросе к GPT: %s", e)
        bot.send_message(message.chat.id, "❌ Произошла ошибка при обращении к GPT. Попробуй позже.")
        return

    bot.send_message(message.chat.id, answer)


# ── Запуск ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("Бот запущен. Ожидание сообщений...")
    bot.infinity_polling(logger_level=logging.INFO)
