from openai import AsyncOpenAI

from assistant.config import Config

_SYSTEM_PROMPT = "Ты ассистент Сбербанка, отвечающий на вопросы по документам."
_TIMEOUT = 60


class Llm:
    def __init__(self, config: Config) -> None:
        self._model = config.llm_model
        self._client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=_TIMEOUT,
        )

    async def complete(self, messages: list[dict[str, str]]) -> str:
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "system", "content": _SYSTEM_PROMPT}, *messages],
        )
        return response.choices[0].message.content or ""
