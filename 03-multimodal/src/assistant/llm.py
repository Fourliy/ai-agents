import json

from openai import AsyncOpenAI

from assistant.config import Config

_ENTRY_SCHEMA = {
    "name": "entry",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "transactions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "date": {"type": ["string", "null"]},
                        "time": {"type": ["string", "null"]},
                        "direction": {"type": "string", "enum": ["доход", "расход"]},
                        "amount": {"type": "number"},
                        "kind": {
                            "type": "string",
                            "enum": ["повседневные", "периодические", "разовые"],
                        },
                        "category": {"type": "string"},
                        "description": {"type": "string"},
                    },
                    "required": [
                        "date",
                        "time",
                        "direction",
                        "amount",
                        "kind",
                        "category",
                        "description",
                    ],
                },
            },
            "reply": {"type": "string"},
        },
        "required": ["transactions", "reply"],
    },
}


class Llm:
    def __init__(self, config: Config) -> None:
        self._model = config.model
        self._vision_model = config.vision_model
        self._prompt = config.system_prompt
        self._client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=60,
        )

    async def parse(
        self,
        messages: list[dict],
        rows: list[dict],
        image: str | None = None,
    ) -> dict:
        table = json.dumps(rows, ensure_ascii=False)
        rules = (
            f"{self._prompt}\n\nТекущая таблица уже записана:\n{table}\n\n"
            "В transactions верни только новые строки из последней реплики. "
            "Строки из таблицы не копируй. "
            "Категорию бери только из последней реплики, не из старых трат. "
            "Если бот только что спросил, на что отнести сумму, а пользователь назвал предмет, "
            "запиши сумму из предыдущей реплики. "
            "В reply — одно короткое предложение совета, без повтора суммы и категории. "
            "Если нельзя понять сумму или направление, тоже верни пустой список и один вопрос."
        )
        chat = messages
        model = self._model
        limit = 800
        if image:
            rules = (
                f"{self._prompt}\n\nТекущая таблица уже записана:\n{table}\n\n"
                "Это фото чека. В transactions верни каждую купленную позицию отдельной строкой. "
                "Не объединяй товары и не заменяй их одной строкой с итогом. "
                "Если на чеке две позиции, в списке должно быть два элемента. "
                "Название и сумму каждой позиции бери с чека. "
                "Строки из таблицы не копируй. "
                "Если позиций не видно, верни пустой список и один вопрос. "
                "В reply — одно короткое предложение совета, без повтора сумм."
            )
            chat = [
                *messages[:-1],
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": str(messages[-1]["content"])},
                        {"type": "image_url", "image_url": {"url": image}},
                    ],
                },
            ]
            model = self._vision_model
            limit = 1200
        response = await self._client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": rules}, *chat],
            max_tokens=limit,
            extra_body={"reasoning": {"enabled": False}},
            response_format={"type": "json_schema", "json_schema": _ENTRY_SCHEMA},
        )
        content = response.choices[0].message.content or ""
        data = json.loads(content)
        transactions = data.get("transactions") if isinstance(data, dict) else None
        reply = data.get("reply") if isinstance(data, dict) else None
        if not isinstance(transactions, list) or not isinstance(reply, str):
            raise ValueError("пустой ответ")
        return data

    async def advise(
        self,
        income: float,
        expense: float,
        balance: float,
        rows: list[dict],
    ) -> str:
        table = json.dumps(rows, ensure_ascii=False)
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": self._prompt},
                {
                    "role": "user",
                    "content": (
                        f"Доходы: {income}\nРасходы: {expense}\nБаланс: {balance}\n"
                        f"Таблица: {table}\n"
                        "Дай один короткий совет и не повторяй эти итоги."
                    ),
                },
            ],
            max_tokens=200,
            extra_body={"reasoning": {"enabled": False}},
        )
        return response.choices[0].message.content or ""
