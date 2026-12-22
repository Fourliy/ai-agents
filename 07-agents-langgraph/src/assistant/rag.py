from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

from assistant.config import Config
from assistant.index import Index
from assistant.reranker import Reranker

_QUERY_TEMPERATURE = 0.4
_ANSWER_TEMPERATURE = 0.2
_TIMEOUT = 60

_SYSTEM_TEMPLATE = """
Ты ассистент Сбербанка, отвечающий на вопросы по документам. Answer the user's questions based on the conversation history and below context retrieved for the last question. If the context mentions facts, terms, or deposit names related to the question, answer from those facts. Answer 'Я не нашел ответа на ваш вопрос!' only when the context does not mention the topic. Use three sentences maximum and keep the answer concise.\n\nContext retrieved for the last question:\n\n{context}
"""

_QUERY_PROMPT = ChatPromptTemplate.from_messages(
    [
        MessagesPlaceholder(variable_name="messages"),
        (
            "user",
            "Transform last user message to a search query in Russian language according to the whole conversation history above to further retrieve the information relevant to the conversation. Try to thorougly analyze all message to generate the most relevant query. The longer result better than short. Let it be better more abstract than specific. Only respond with the query, nothing else.",
        ),
    ]
)

_ANSWER_PROMPT = ChatPromptTemplate(
    [
        ("system", _SYSTEM_TEMPLATE),
        ("placeholder", "{messages}"),
    ]
)


def format_chunks(chunks: list[Document]) -> str:
    return "\n\n".join(chunk.page_content for chunk in chunks)


class Rag:
    def __init__(
        self,
        config: Config,
        index: Index,
        reranker: Reranker | None = None,
    ) -> None:
        self._index = index
        self._reranker = reranker
        self._query_chain = (
            _QUERY_PROMPT
            | ChatOpenAI(
                model=config.query_model,
                temperature=_QUERY_TEMPERATURE,
                api_key=config.api_key,
                base_url=config.base_url,
                timeout=_TIMEOUT,
                extra_body={"reasoning": {"enabled": False}},
            )
            | StrOutputParser()
        )
        self._answer_chain = (
            _ANSWER_PROMPT
            | ChatOpenAI(
                model=config.llm_model,
                temperature=_ANSWER_TEMPERATURE,
                api_key=config.api_key,
                base_url=config.base_url,
                timeout=_TIMEOUT,
                extra_body={"reasoning": {"enabled": False}},
            )
            | StrOutputParser()
        )
        self._chain = (
            RunnablePassthrough.assign(query=self._query_chain)
            | RunnablePassthrough.assign(documents=self._retrieve)
            | RunnablePassthrough.assign(answer=self._answer)
            | (lambda item: (item["answer"], item["documents"]))
        )

    async def answer(self, messages: list[BaseMessage]) -> tuple[str, list[Document]]:
        return await self._chain.ainvoke({"messages": messages})

    def answer_sync(self, messages: list[BaseMessage]) -> tuple[str, list[Document]]:
        return self._chain.invoke({"messages": messages})

    def _retrieve(self, item: dict) -> list[Document]:
        documents = self._index.retrieve(item["query"])
        if self._reranker is None:
            return documents
        return self._reranker.rerank(item["query"], documents)

    def _answer(self, item: dict) -> str:
        return self._answer_chain.invoke(
            {
                "context": format_chunks(item["documents"]),
                "messages": item["messages"],
            }
        )
