import base64
import logging
import re
from io import BytesIO

from aiogram import Bot as TelegramBot
from aiogram import Dispatcher
from aiogram import F
from aiogram.types import Message

from assistant.config import Config
from assistant.history import History
from assistant.ledger import Ledger
from assistant.llm import Llm

logger = logging.getLogger(__name__)

_TELEGRAM_LIMIT = 4096
_START = "Пришлите трату, доход или фото чека. Баланс — /balance."
_NOISE = {
    "еще",
    "ещё",
    "на",
    "за",
    "это",
    "тоже",
    "просто",
    "руб",
    "рублей",
    "рубля",
    "р",
    "потратил",
    "потратила",
    "получил",
    "получила",
    "купил",
    "купила",
    "оплатил",
    "оплатила",
    "доход",
    "расход",
    "сегодня",
    "вчера",
    "утром",
    "вечером",
    "примерно",
    "около",
    "и",
    "а",
    "же",
    "ну",
}


def _subject_question(text: str) -> str | None:
    amounts = re.findall(r"\d+(?:[.,]\d+)?", text)
    words = re.findall(r"[a-zа-яё]+", text.lower())
    if not amounts or any(word not in _NOISE for word in words):
        return None
    if len(amounts) == 1:
        return f"На что отнести {amounts[0]}?"
    return "На что отнести эти суммы?"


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


def _command(text: str) -> str:
    token = text.strip().split(maxsplit=1)[0]
    return token.split("@", 1)[0]


def _money(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return text or "0"


def _valid(row: dict) -> bool:
    amount = row.get("amount")
    if row.get("direction") not in ("доход", "расход"):
        return False
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        return False
    return amount > 0


def _same(left: dict, right: dict) -> bool:
    keys = ("date", "time", "direction", "amount", "category", "description")
    return all(left.get(key) == right.get(key) for key in keys)


def _confirm(rows: list[dict]) -> str:
    lines = [
        f"{row['direction']} {_money(row['amount'])}, {row['category']}: {row['description']}"
        for row in rows
    ]
    if len(lines) == 1:
        return f"Записал: {lines[0]}."
    return "Записал:\n" + "\n".join(lines)


def _filled(row: dict, day: str, clock: str) -> dict:
    date = row.get("date")
    time = row.get("time")
    return {
        "date": date.strip() if isinstance(date, str) and date.strip() else day,
        "time": time.strip() if isinstance(time, str) and time.strip() else clock,
        "direction": row["direction"],
        "amount": float(row["amount"]),
        "kind": row.get("kind") or "",
        "category": row.get("category") or "",
        "description": row.get("description") or "",
    }


class Bot:
    def __init__(self, config: Config, history: History, ledger: Ledger, llm: Llm) -> None:
        self._history = history
        self._ledger = ledger
        self._llm = llm
        self._telegram = TelegramBot(token=config.token)
        self._dispatcher = Dispatcher()
        self._dispatcher.message.register(self._on_text, F.text)
        self._dispatcher.message.register(self._on_photo, F.photo)
        self._dispatcher.message.register(self._on_other)

    async def run(self) -> None:
        await self._dispatcher.start_polling(self._telegram)

    async def _on_text(self, message: Message) -> None:
        chat_id = message.chat.id
        command = _command(message.text or "")
        if command == "/start":
            logger.info("Чат %s", chat_id)
            await message.answer(_START)
            return
        if command == "/balance":
            await self._on_balance(message)
            return
        logger.info("Чат %s", chat_id)
        text = message.text or ""
        self._history.add(chat_id, "user", text)
        question = _subject_question(text)
        if question:
            self._history.add(chat_id, "assistant", question)
            await message.answer(question)
            return
        moment = message.date.astimezone()
        await self._apply(
            message,
            moment.strftime("%Y-%m-%d"),
            moment.strftime("%H:%M"),
        )

    async def _on_photo(self, message: Message) -> None:
        chat_id = message.chat.id
        logger.info("Чат %s", chat_id)
        note = (message.caption or "").strip() or "фото чека"
        self._history.add(chat_id, "user", note)
        moment = message.date.astimezone()
        try:
            buffer = BytesIO()
            file = await self._telegram.get_file(message.photo[-1].file_id)
            await self._telegram.download_file(file.file_path, buffer)
            encoded = base64.b64encode(buffer.getvalue()).decode()
        except Exception as exc:
            logger.info("Чат %s, %s", chat_id, exc)
            await message.answer("Не удалось получить ответ.")
            return
        await self._apply(
            message,
            moment.strftime("%Y-%m-%d"),
            moment.strftime("%H:%M"),
            f"data:image/jpeg;base64,{encoded}",
        )

    async def _apply(
        self,
        message: Message,
        day: str,
        clock: str,
        image: str | None = None,
    ) -> None:
        chat_id = message.chat.id
        try:
            parsed = await self._llm.parse(
                self._history.messages(chat_id),
                self._ledger.rows(),
                image,
            )
        except Exception as exc:
            logger.info("Чат %s, %s", chat_id, exc)
            await message.answer("Не удалось получить ответ.")
            return
        reply = parsed.get("reply", "")
        if not isinstance(reply, str) or not reply.strip():
            logger.info("Чат %s, пустой ответ", chat_id)
            await message.answer("Не удалось получить ответ.")
            return
        added: list[dict] = []
        existing = self._ledger.rows()
        for row in parsed["transactions"]:
            if not isinstance(row, dict) or not _valid(row):
                continue
            filled = _filled(row, day, clock)
            if any(_same(filled, old) for old in existing):
                continue
            self._ledger.add(filled)
            existing.append(filled)
            added.append(filled)
        text = f"{_confirm(added)}\n\n{reply.strip()}" if added else reply.strip()
        self._history.add(chat_id, "assistant", text)
        for part in _parts(text):
            await message.answer(part)

    async def _on_balance(self, message: Message) -> None:
        chat_id = message.chat.id
        logger.info("Чат %s, отчёт отправлен", chat_id)
        income, expense, balance = self._ledger.totals()
        try:
            advice = await self._llm.advise(income, expense, balance, self._ledger.rows())
        except Exception as exc:
            logger.info("Чат %s, %s", chat_id, exc)
            advice = ""
        if not advice.strip():
            advice = "Не удалось получить совет."
        text = (
            f"Доходы: {_money(income)}\n"
            f"Расходы: {_money(expense)}\n"
            f"Баланс: {_money(balance)}\n\n"
            f"{advice}"
        )
        self._history.add(chat_id, "user", message.text or "")
        self._history.add(chat_id, "assistant", text)
        for part in _parts(text):
            await message.answer(part)

    async def _on_other(self, message: Message) -> None:
        logger.info("Чат %s, сообщение пропущено", message.chat.id)
        await message.answer("Принимаю текст и фото чека.")
