from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings

from assistant.config import Config

_TIMEOUT = 60


def create_embeddings(provider: str, model: str, config: Config):
    if provider == "huggingface":
        return HuggingFaceEmbeddings(
            model_name=model,
            model_kwargs={"device": config.huggingface_device},
            encode_kwargs={"normalize_embeddings": True},
        )
    return OpenAIEmbeddings(
        model=model,
        api_key=config.api_key,
        base_url=config.embedding_base_url,
        timeout=_TIMEOUT,
        chunk_size=32,
        check_embedding_ctx_length=False,
    )
