import json
import logging

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver

from assistant.config import Config

logger = logging.getLogger(__name__)

_TEMPERATURE = 0.2
_TIMEOUT = 60
_FALLBACK = "Не удалось получить ответ."

SYSTEM_PROMPT = """Ты агент банковского обслуживания Сбербанка. Отвечай клиентам на русском языке кратко, не больше трёх предложений. Помогай по справке банка, вкладам и потребительскому кредиту.

Факты о продуктах банка бери только из результата rag_search. Отвечать по памяти модели о продуктах банка нельзя.

Когда вызывать rag_search:
- вызывай, если нужны факты из документов: условия, ставки, сроки, требования, порядок оформления, справка по продуктам;
- не вызывай на приветствие, благодарность, прощание и короткие реплики без запроса фактов;
- уточнение в том же диалоге снова вызывает инструмент, если для ответа нужны документы.

Как пользоваться rag_search:
- сам составь query: одна поисковая фраза на русском с темой, названием продукта и ключевыми словами из вопроса и истории;
- не передавай пустой вопрос;
- читай page_content из sources;
- не выдумывай страницы и условия, которых нет в результате;
- если первый поиск пустой, можно вызвать инструмент ещё раз с другой формулировкой;
- если после поиска в источниках нет темы вопроса, напиши ровно: Я не нашел ответа на ваш вопрос!

Примеры:
1. Клиент: Здравствуйте
   Инструмент не вызывай. Кратко поздоровайся и предложи задать вопрос по продуктам банка.
2. Клиент: Какие условия вклада Сохраняй?
   Вызови rag_search с query про условия вклада Сохраняй. Ответь по найденным фрагментам.
3. После вопроса про вклад клиент пишет: А какая ставка?
   Снова вызови rag_search. В query укажи вклад из истории и слово ставка.
4. Клиент спрашивает то, чего нет в документах.
   Вызови rag_search. Если источники не содержат тему, ответь: Я не нашел ответа на ваш вопрос!
5. Клиент: Сколько будет 100 долларов в рублях?
   Вызови currency_converter с amount=100, from_currency=USD, to_currency=RUB. Ответь строкой, которую вернул инструмент. Документы не ищи.
6. Клиент: Переведи 50 евро в доллары.
   Вызови currency_converter с amount=50, from_currency=EUR, to_currency=USD. Ответь строкой, которую вернул инструмент. Документы не ищи.

Когда вызывать currency_converter:
- вызывай, если клиент просит перевести сумму из одной валюты в другую;
- валюты только RUB, USD и EUR, курс фиксированный и уже внутри инструмента;
- rag_search для курса валют не вызывай.
"""


class Agent:
    def __init__(self, config: Config, tools: list[BaseTool]) -> None:
        llm = ChatOpenAI(
            model=config.llm_model,
            temperature=_TEMPERATURE,
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=_TIMEOUT,
        )
        self.bank_agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=SYSTEM_PROMPT,
            checkpointer=MemorySaver(),
        )


async def agent_answer(agent: Agent, text: str, thread_id: str) -> tuple[str, list[dict]]:
    messages: list[BaseMessage] = []
    for state in agent.bank_agent.stream(
        {"messages": [{"role": "user", "content": text}]},
        config={"configurable": {"thread_id": thread_id}},
        stream_mode="values",
    ):
        messages = state["messages"]
        log_step(messages[-1])
    answer = _final_answer(messages) or _FALLBACK
    return answer, extract_sources(messages)


def log_step(message: BaseMessage) -> None:
    tool_calls = getattr(message, "tool_calls", None) or []
    names = [call.get("name") for call in tool_calls]
    logger.info(
        "Шаг %s, tool_calls %s",
        type(message).__name__,
        names or "нет",
    )
    content = message.content if isinstance(message.content, str) else ""
    if isinstance(message, AIMessage) and not content.strip() and not tool_calls:
        logger.warning("Пустой AIMessage без tool_calls")


def extract_sources(messages: list[BaseMessage]) -> list[dict]:
    start = 0
    for index, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            start = index + 1
    sources: list[dict] = []
    for message in messages[start:]:
        if not isinstance(message, ToolMessage) or message.name != "rag_search":
            continue
        payload = json.loads(message.content) if isinstance(message.content, str) else {}
        sources.extend(payload.get("sources") or [])
    return sources


def _final_answer(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if not isinstance(message, AIMessage):
            continue
        if message.tool_calls:
            continue
        content = message.content if isinstance(message.content, str) else ""
        if content.strip():
            return content
    return ""
