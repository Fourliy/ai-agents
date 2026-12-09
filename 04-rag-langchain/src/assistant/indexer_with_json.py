import json
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

_DATA = Path(__file__).resolve().parents[2] / "data"
_PDFS = (
    "usl_r_vkladov.pdf",
    "ouk_potrebitelskiy_kredit_lph.pdf",
)
_JSON = "sberbank_help_documents.json"
_CHUNK_SIZE = 1500
_CHUNK_OVERLAP = 0
_SEPARATORS = [r"\n\d+\.\s", r"\n[IVX]+\.\s", r"\n\n", r"\n", r" "]


def reindex_all() -> list[Document]:
    return _pdf_chunks() + _json_documents()


def _pdf_chunks() -> list[Document]:
    pages: list[Document] = []
    for name in _PDFS:
        pages.extend(PyPDFLoader(str(_DATA / name)).load())
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=_CHUNK_SIZE,
        chunk_overlap=_CHUNK_OVERLAP,
        separators=_SEPARATORS,
        is_separator_regex=True,
    )
    return splitter.split_documents(pages)


def _json_documents() -> list[Document]:
    payload = json.loads((_DATA / _JSON).read_text(encoding="utf-8"))
    return [
        Document(
            page_content=item["full_text"],
            metadata={"source": _JSON},
        )
        for item in payload
    ]
