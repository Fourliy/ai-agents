import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.tools import BaseTool, tool

from assistant.index import Index
from assistant.reranker import Reranker


def create_rag_search(index: Index, reranker: Reranker | None = None) -> BaseTool:
    @tool
    def rag_search(query: str) -> str:
        """Ищет фрагменты справки Сбербанка, условий вкладов и условий потребительского кредита.

        Args:
            query: поисковая фраза на русском по текущему вопросу и истории диалога.

        Returns:
            JSON-строка {"sources": [...]}: source — имя файла, page_content — полный текст чанка,
            page — номер страницы PDF начиная с 1. Если ничего не найдено: {"sources": []}.
        """
        documents = index.retrieve(query)
        if reranker is not None:
            documents = reranker.rerank(query, documents)
        sources = [_source(document) for document in documents]
        return json.dumps({"sources": sources}, ensure_ascii=False)

    return rag_search


@tool
def currency_converter(amount: float, from_currency: str, to_currency: str) -> str:
    """
    Конвертирует сумму из одной валюты в другую (USD, EUR, RUB).

    Args:
        amount: сумма для конвертации
        from_currency: исходная валюта (USD/EUR/RUB)
        to_currency: целевая валюта (USD/EUR/RUB)

    Returns:
        Строка с результатом конвертации.
    """
    rates = {"USD": 1.0, "EUR": 0.92, "RUB": 92.5}
    converted = amount / rates[from_currency] * rates[to_currency]
    return f"{amount} {from_currency} = {converted:.2f} {to_currency}"


def _source(document: Document) -> dict:
    item: dict = {
        "source": Path(str(document.metadata.get("source", "unknown"))).name,
        "page_content": document.page_content,
    }
    page = document.metadata.get("page")
    if isinstance(page, int):
        item["page"] = page + 1
    return item
