import asyncio
import logging
import sys

from assistant.agent import Agent
from assistant.bot import Bot
from assistant.config import Config
from assistant.index import Index
from assistant.rag import Rag
from assistant.reranker import Reranker
from assistant.tools import create_rag_search, currency_converter


def main() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    logger = logging.getLogger("assistant")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    config = Config()
    index = Index(config)
    try:
        count = index.rebuild()
    except Exception as exc:
        logger.info("Не удалось построить индекс: %s", exc)
        raise SystemExit(1) from exc
    reranker = Reranker(config) if config.retrieval_mode == "hybrid_reranker" else None
    rag_search = create_rag_search(index, reranker)
    agent = Agent(config, [rag_search, currency_converter])
    rag = Rag(config, index, reranker)
    bot = Bot(config, agent, rag, index)
    logger.info(
        "Бот запущен, режим %s, модели %s, %s, %s, %s, чанков %s",
        config.retrieval_mode,
        config.llm_model,
        config.query_model,
        config.embedding_model,
        config.cross_encoder_model,
        count,
    )
    asyncio.run(bot.run())


if __name__ == "__main__":
    main()
