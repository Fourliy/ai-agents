import logging
import os
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)


class Config:
    def __init__(self) -> None:
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        self.token = self._required("TELEGRAM_BOT_TOKEN")
        self.api_key = self._required("OPENAI_API_KEY")
        self.base_url = self._required("OPENAI_BASE_URL")
        self.llm_model = self._required("LLM_MODEL")
        self.query_model = self._required("QUERY_MODEL")
        self.embedding_model = self._required("EMBEDDING_MODEL")
        self.retriever_k = self._retriever_k()

    def _required(self, name: str) -> str:
        value = os.environ.get(name, "").strip()
        if not value:
            logger.info("Не задана переменная %s", name)
            raise SystemExit(f"Не задана переменная {name}")
        return value

    def _retriever_k(self) -> int:
        raw = self._required("RETRIEVER_K")
        if not raw.isdigit() or int(raw) < 1:
            logger.info("Неверное значение RETRIEVER_K")
            raise SystemExit("RETRIEVER_K должно быть целым числом больше нуля")
        return int(raw)
