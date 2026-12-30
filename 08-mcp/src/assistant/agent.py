import json
import logging

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver

from assistant.config import Config
from assistant.mcp_client import load_mcp_tools

logger = logging.getLogger(__name__)

_TEMPERATURE = 0.2
_TIMEOUT = 60
_FALLBACK = "Не удалось получить ответ."

SYSTEM_PROMPT = """Ты агент банковского обслуживания Сбербанка. Отвечай по-русски кратко, не больше трёх предложений.
На приветствие или благодарность отвечай без инструментов. Факты о продуктах и курсах бери только из результатов инструментов.
rag_search ищет справку и подробные условия в PDF и JSON: например, «Какие условия вклада Сохраняй по документам?» → query="условия вклада Сохраняй".
Для rag_search составь поисковую фразу с темой и названием продукта, учитывай историю и читай page_content из sources. Не придумывай условия или страницы.
Не используй rag_search для запроса текущих витринных ставок, акций или валютных курсов. Если нужного инструмента нет или он вернул ошибку, сообщи, что данные сейчас недоступны. Если поиск не нашёл ответа, напиши: Я не нашел ответа на ваш вопрос!
"""

_MCP_PROMPTS = {
    "search_products": """search_products ищет текущие продукты и их витринные условия: вклады, кредиты, карты, счета, ставки и акции. Для таких вопросов вызывай search_products вместо rag_search.
Передай название продукта, код типа или несколько ключевых слов без слов вроде «какие» и «сейчас». Если результатов нет, попробуй укоротить запрос до типа или названия.
«Какие сейчас ставки по вкладам?» → search_products(query="deposit"). «Какие есть акции по дебетовым картам?» → search_products(query="debit_card").
Указывай, что ставки взяты из каталога, с датой проверки и ссылкой source_url, если они есть в результате. Передавай условия максимальной ставки без подмены: «новые деньги» не то же самое, что возможность пополнять вклад. Не обещай ставку «до» всем клиентам.""",
    "currency_converter": """currency_converter обязателен при каждом вопросе о курсе или конвертации, даже если курс уже был в истории. Не вызывай поиск для валют.
«Какой курс доллара?» → currency_converter(amount=1, from_currency="USD", to_currency="RUB").
«Сколько будет 1000 долларов в рублях?» → currency_converter(amount=1000, from_currency="USD", to_currency="RUB").
На вопрос о курсе укажи rate и rate_date. На вопрос о сумме обязательно укажи исходное amount и итоговое converted_amount с валютами; одного курса недостаточно. Укажи, что это курс ЦБ РФ, не тариф банка.""",
    "deposit_income": """deposit_income считает доход по вкладу без капитализации, когда в вопросе есть сумма, ставка и срок.
«Сколько я получу, если положу 100000 рублей под 13,5% на 4 месяца?» → deposit_income(amount=100000, annual_rate_percent=13.5, months=4).
Если ставки в вопросе нет, сначала найди её через search_products и только потом считай. В ответе назови income, total и что расчёт без капитализации.""",
}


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
            system_prompt="\n\n".join(
                [SYSTEM_PROMPT]
                + [_MCP_PROMPTS[tool.name] for tool in tools if tool.name in _MCP_PROMPTS]
            ),
            checkpointer=MemorySaver(),
        )


async def create_bank_agent(config: Config, rag_search: BaseTool) -> Agent:
    mcp_tools = [tool for tool in await load_mcp_tools() if tool.name in _MCP_PROMPTS]
    tools = [rag_search, *mcp_tools]
    logger.info("Инструменты агента: %s", ", ".join(tool.name for tool in tools))
    return Agent(config, tools)


async def initialize_agent(config: Config, rag_search: BaseTool) -> Agent:
    return await create_bank_agent(config, rag_search)


async def agent_answer(agent: Agent, text: str, thread_id: str) -> tuple[str, list[dict]]:
    messages: list[BaseMessage] = []
    async for state in agent.bank_agent.astream(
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
    if isinstance(message, AIMessage) and not message.text.strip() and not tool_calls:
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
        if isinstance(message, HumanMessage):
            break
        if not isinstance(message, AIMessage):
            continue
        if message.tool_calls:
            continue
        content = message.text
        if content.strip():
            return content
    return ""
