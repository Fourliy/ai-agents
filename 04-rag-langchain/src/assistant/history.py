from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

_LIMIT = 20


class History:
    def __init__(self) -> None:
        self._chats: dict[int, list[BaseMessage]] = {}

    def add_user(self, chat_id: int, content: str) -> None:
        self._add(chat_id, HumanMessage(content=content))

    def add_assistant(self, chat_id: int, content: str) -> None:
        self._add(chat_id, AIMessage(content=content))

    def messages(self, chat_id: int) -> list[BaseMessage]:
        return self._chats.get(chat_id, [])

    def _add(self, chat_id: int, message: BaseMessage) -> None:
        messages = self._chats.setdefault(chat_id, [])
        messages.append(message)
        del messages[:-_LIMIT]
