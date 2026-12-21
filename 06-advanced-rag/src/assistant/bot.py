import asyncio
import logging
from pathlib import Path

from aiogram import Bot as TelegramBot
from aiogram import Dispatcher
from aiogram import F
from aiogram.filters import Command
from aiogram.types import Message
from langchain_core.documents import Document

from assistant.config import Config
from assistant.history import History
from assistant.index import Index
from assistant.indexer_with_json import reindex_all
from assistant.rag import Rag

logger = logging.getLogger(__name__)

_TELEGRAM_LIMIT = 4096


def format_sources(documents: list[Document]) -> str:
    grouped: dict[str, list[int]] = {}
    order: list[str] = []
    for document in documents:
        name = Path(str(document.metadata.get("source", "unknown"))).name
        if name not in grouped:
            grouped[name] = []
            order.append(name)
        page = document.metadata.get("page")
        if isinstance(page, int) and page + 1 not in grouped[name]:
            grouped[name].append(page + 1)
    parts: list[str] = []
    for name in order:
        pages = grouped[name]
        if pages:
            numbers = ", ".join(str(page) for page in sorted(pages))
            parts.append(f"{name} (стр. {numbers})")
        else:
            parts.append(name)
    if not parts:
        return ""
    return "📚 Источники: " + ", ".join(parts)


def _parts(text: str) -> list[str]:
    parts: list[str] = []
    rest = text
    while rest:
        if len(rest) <= _TELEGRAM_LIMIT:
            parts.append(rest)
            break
        cut = rest.rfind("\n", 0, _TELEGRAM_LIMIT)
        if cut <= 0:
            cut = _TELEGRAM_LIMIT
        parts.append(rest[:cut])
        rest = rest[cut:].lstrip("\n")
    return parts


class Bot:
    def __init__(
        self, config: Config, history: History, rag: Rag, index: Index
    ) -> None:
        self._history = history
        self._rag = rag
        self._index = index
        self._show_sources = config.show_sources
        self._config = config
        self._index.load = reindex_all
        self._telegram = TelegramBot(token=config.token)
        self._dispatcher = Dispatcher()
        self._dispatcher.message.register(self._on_index_status, Command("index_status"))
        self._dispatcher.message.register(self._on_index, Command("index"))
        self._dispatcher.message.register(
            self._on_evaluate, Command("evaluate_dataset")
        )
        self._dispatcher.message.register(self._on_text, F.text)
        self._dispatcher.message.register(self._on_other)

    async def run(self) -> None:
        await self._dispatcher.start_polling(self._telegram)

    async def _on_index_status(self, message: Message) -> None:
        logger.info("Чат %s", message.chat.id)
        await message.answer(str(self._index.count))

    async def _on_index(self, message: Message) -> None:
        chat_id = message.chat.id
        try:
            count = self._index.rebuild()
        except Exception as exc:
            logger.info("Чат %s, %s", chat_id, exc)
            await message.answer("Не удалось построить индекс.")
            return
        logger.info("Чат %s, чанков %s", chat_id, count)
        await message.answer(str(count))

    async def _on_evaluate(self, message: Message) -> None:
        chat_id = message.chat.id
        logger.info("Чат %s", chat_id)
        await message.answer("Оцениваю датасет. Это может занять несколько минут.")
        try:
            from assistant.evaluation import Evaluation

            text = await asyncio.to_thread(Evaluation(self._config, self._rag).run)
        except Exception as exc:
            logger.info("Чат %s, %s", chat_id, exc)
            await message.answer("Не удалось оценить датасет.")
            return
        if not text.strip():
            logger.info("Чат %s, пустой результат оценки", chat_id)
            await message.answer("Не удалось оценить датасет.")
            return
        for part in _parts(text):
            await message.answer(part)

    async def _on_text(self, message: Message) -> None:
        chat_id = message.chat.id
        logger.info("Чат %s", chat_id)
        self._history.add_user(chat_id, message.text or "")
        try:
            answer, documents = await self._rag.answer(self._history.messages(chat_id))
        except Exception as exc:
            logger.info("Чат %s, %s", chat_id, exc)
            await message.answer("Не удалось получить ответ.")
            return
        if not answer.strip():
            logger.info("Чат %s, пустой ответ", chat_id)
            await message.answer("Не удалось получить ответ.")
            return
        self._history.add_assistant(chat_id, answer)
        text = answer
        if self._show_sources:
            sources = format_sources(documents)
            if sources:
                text = f"{answer}\n\n{sources}"
        for part in _parts(text):
            await message.answer(part)

    async def _on_other(self, message: Message) -> None:
        logger.info("Чат %s, сообщение пропущено", message.chat.id)
        await message.answer("Принимаю только текст.")
