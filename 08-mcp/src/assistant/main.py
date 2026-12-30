import asyncio
import logging
import sys

from assistant.agent import initialize_agent
from assistant.bot import Bot
from assistant.config import Config
from assistant.index import Index
from assistant.reranker import Reranker
from assistant.tools import create_rag_search


async def main() -> None:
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
    agent = await initialize_agent(config, rag_search)
    bot = Bot(config, agent, index)
    logger.info(
        "Бот запущен, режим %s, модели %s, %s, %s, чанков %s",
        config.retrieval_mode,
        config.llm_model,
        config.embedding_model,
        config.cross_encoder_model,
        count,
    )
    await bot.run()


if __name__ == "__main__":
    asyncio.run(main())
