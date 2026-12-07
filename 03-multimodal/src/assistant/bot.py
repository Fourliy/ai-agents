import asyncio
import base64
import logging
import re
import time
from io import BytesIO

from aiogram import Bot as TelegramBot
from aiogram import Dispatcher
from aiogram import F
from aiogram.types import Message

from assistant.config import Config
from assistant.history import History
from assistant.ledger import Ledger
from assistant.llm import Llm
from assistant.speech import Speech

logger = logging.getLogger(__name__)

_TELEGRAM_LIMIT = 4096
_START = "Пришлите трату, доход, фото чека или голосовое. Баланс — /balance."
_HEARD = "Разбираю голос."
_NO_SPEECH = "Не удалось разобрать голос."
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


_TOTAL_WORDS = {"итого", "итог", "всего", "total", "сдача", "оплата", "оплате", "скидка", "ндс"}
_SKIP_LINE = ("ндс", "предоплат", "наличн", "безнал", "получен", "кассир")
_FILL = _NOISE | {
    "and",
    "the",
    "for",
    "of",
    "with",
    "is",
    "on",
    "to",
    "a",
    "item",
    "price",
    "rub",
    "rubles",
}
_NO_PRICES = "Не вижу цен на чеке."


_INCOME = (
    "получил",
    "получила",
    "зарплат",
    "заработал",
    "заработала",
    "доход",
    "пришло",
    "премия",
)


def _row_from_text(text: str, day: str, clock: str) -> dict | None:
    amounts = re.findall(r"\d+(?:[.,]\d+)?", text)
    words = [
        word
        for word in re.findall(r"[a-zа-яё]+", text.lower())
        if word not in _NOISE
    ]
    if len(amounts) != 1 or not words:
        return None
    lowered = text.lower()
    direction = "доход" if any(mark in lowered for mark in _INCOME) else "расход"
    return {
        "date": day,
        "time": clock,
        "direction": direction,
        "amount": float(amounts[0].replace(",", ".")),
        "kind": "повседневные",
        "category": words[0],
        "description": text.strip(),
    }


def _rows_from_receipt(text: str, day: str, clock: str) -> list[dict]:
    cleaned = re.sub(r"\d{1,2}[./]\d{1,2}[./]\d{2,4}", " ", text)
    cleaned = re.sub(r"\d{1,2}:\d{2}", " ", cleaned)
    body = re.split(
        r"(?i)\b(?:итого|итог|всего|total|сдача|к оплате)\b",
        cleaned,
        maxsplit=1,
    )[0]
    rows: list[dict] = []
    for piece in re.split(r"[\n;]+", body):
        if any(mark in piece.lower() for mark in _SKIP_LINE):
            continue
        if "=" in piece:
            name_part, tail = piece.rsplit("=", 1)
            shown_marks = re.findall(r"\d+[.,]\d{1,2}|\d{1,6}", tail)
            if not shown_marks:
                continue
            shown = shown_marks[-1]
            name_part = re.sub(
                r"\d+(?:[.,]\d+)?\s*\*\s*\d+(?:[.,]\d+)?",
                " ",
                name_part,
            )
            words = _item_words(name_part)
        else:
            decimals = list(re.finditer(r"\d+[.,]\d{1,2}", piece))
            integers = list(re.finditer(r"\d{1,6}", piece))
            mark = decimals[-1] if decimals else (integers[-1] if integers else None)
            if mark is None or re.match(r"\s*%", piece[mark.end() :]):
                continue
            shown = mark.group()
            words = _item_words(piece[: mark.start()])
        amount = float(shown.replace(",", "."))
        if not words or amount <= 0:
            continue
        rows.append(_receipt_row(words, amount, shown, day, clock))
    return rows


def _item_words(text: str) -> list[str]:
    return [
        word
        for word in re.findall(r"[a-zа-яё]+", text.lower())
        if word not in _FILL and word not in _TOTAL_WORDS
    ]


def _receipt_row(words: list[str], amount: float, shown: str, day: str, clock: str) -> dict:
    named = [word for word in words if re.search(r"[а-яё]", word)] or words
    return {
        "date": day,
        "time": clock,
        "direction": "расход",
        "amount": amount,
        "kind": "повседневные",
        "category": named[0] if len(named) <= 3 else named[-1],
        "description": f"{' '.join(named[:4])} {shown}",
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


def _date(value: object, fallback: str) -> str:
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
        return value.strip()
    return fallback


def _clock(value: object, fallback: str) -> str:
    if isinstance(value, str) and re.fullmatch(r"\d{2}:\d{2}", value.strip()):
        return value.strip()
    return fallback


def _filled(row: dict, day: str, clock: str) -> dict:
    return {
        "date": _date(row.get("date"), day),
        "time": _clock(row.get("time"), clock),
        "direction": row["direction"],
        "amount": float(row["amount"]),
        "kind": row.get("kind") or "",
        "category": row.get("category") or "",
        "description": row.get("description") or "",
    }


class Bot:
    def __init__(
        self,
        config: Config,
        history: History,
        ledger: Ledger,
        llm: Llm,
        speech: Speech,
    ) -> None:
        self._history = history
        self._ledger = ledger
        self._llm = llm
        self._speech = speech
        self._telegram = TelegramBot(token=config.token)
        self._dispatcher = Dispatcher()
        self._dispatcher.message.register(self._on_text, F.text)
        self._dispatcher.message.register(self._on_photo, F.photo)
        self._dispatcher.message.register(self._on_voice, F.voice)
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
            text,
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
        day = moment.strftime("%Y-%m-%d")
        clock = moment.strftime("%H:%M")
        try:
            seen = await self._llm.read_receipt(
                f"data:image/jpeg;base64,{encoded}",
                str(time.time_ns()),
            )
        except Exception as exc:
            logger.info("Чат %s, %s", chat_id, exc)
            await message.answer("Не удалось получить ответ.")
            return
        added: list[dict] = []
        existing = self._ledger.rows()
        for row in _rows_from_receipt(seen, day, clock):
            if any(_same(row, old) for old in existing):
                continue
            self._ledger.add(row)
            existing.append(row)
            added.append(row)
        text = _confirm(added) if added else _NO_PRICES
        self._history.add(chat_id, "assistant", text)
        for part in _parts(text):
            await message.answer(part)

    async def _on_voice(self, message: Message) -> None:
        chat_id = message.chat.id
        logger.info("Чат %s", chat_id)
        await message.answer(_HEARD)
        try:
            voice = message.voice
            if voice is None:
                await message.answer(_NO_SPEECH)
                return
            buffer = BytesIO()
            file = await self._telegram.get_file(voice.file_id)
            await self._telegram.download_file(file.file_path, buffer)
            heard = await asyncio.to_thread(self._speech.transcribe, buffer.getvalue())
        except Exception as exc:
            logger.info("Чат %s, %s", chat_id, exc)
            await message.answer(_NO_SPEECH)
            return
        heard = heard.strip()
        if not heard:
            await message.answer(_NO_SPEECH)
            return
        self._history.add(chat_id, "user", heard)
        question = _subject_question(heard)
        if question:
            answer = f"Услышал: {heard}\n\n{question}"
            self._history.add(chat_id, "assistant", answer)
            await message.answer(answer)
            return
        moment = message.date.astimezone()
        await self._apply(
            message,
            moment.strftime("%Y-%m-%d"),
            moment.strftime("%H:%M"),
            heard,
        )

    async def _apply(self, message: Message, day: str, clock: str, source: str) -> None:
        chat_id = message.chat.id
        try:
            parsed = await self._llm.parse(
                self._history.messages(chat_id),
                self._ledger.rows(),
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
        if not added:
            fallback = _row_from_text(source, day, clock)
            if fallback and not any(_same(fallback, old) for old in existing):
                self._ledger.add(fallback)
                added.append(fallback)
        body = f"{_confirm(added)}\n\n{reply.strip()}" if added else reply.strip()
        text = f"Услышал: {source}\n\n{body}" if message.voice else body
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
        await message.answer("Принимаю текст, фото чека и голосовое.")
