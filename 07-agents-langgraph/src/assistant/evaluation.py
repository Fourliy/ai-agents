import json
import math
import subprocess
import sys
import tempfile
import types
from pathlib import Path

from langchain_core.messages import HumanMessage
from langsmith import Client

from assistant.config import Config
from assistant.rag import Rag

_METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
    "answer_similarity",
    "context_recall",
    "context_precision",
)
_LABELS = {
    "faithfulness": "Обоснованность (нет галлюцинаций)",
    "answer_relevancy": "Релевантность ответа",
    "answer_correctness": "Правильность ответа",
    "answer_similarity": "Похожесть на эталон",
    "context_recall": "Полнота контекста",
    "context_precision": "Точность поиска",
}
_TIMEOUT = 180


def _allow_ragas_import() -> None:
    # ragas 0.3.3 импортирует Vertex при загрузке, а в текущем langchain-community его нет.
    import langchain_community.llms as llms

    if "langchain_community.chat_models.vertexai" not in sys.modules:
        module = types.ModuleType("langchain_community.chat_models.vertexai")

        class ChatVertexAI:
            pass

        module.ChatVertexAI = ChatVertexAI
        sys.modules["langchain_community.chat_models.vertexai"] = module
    if not hasattr(llms, "VertexAI"):

        class VertexAI:
            pass

        llms.VertexAI = VertexAI


class Evaluation:
    def __init__(self, config: Config, rag: Rag) -> None:
        self._config = config
        self._rag = rag

    def run(self) -> str:
        if not self._config.ragas_llm_model or not self._config.ragas_embedding_model:
            return "Не заданы RAGAS_LLM_MODEL или RAGAS_EMBEDDING_MODEL."
        if not self._config.langsmith_dataset:
            return "Не задана переменная LANGSMITH_DATASET."

        client = Client()
        stored = self._run_dataset(client)
        if stored is None:
            return "В датасете LangSmith нет примеров. Сначала выполните make dataset-upload."
        questions, answers, contexts, ground_truths, run_ids = stored

        scores = _scores_in_subprocess(
            {
                "questions": questions,
                "answers": answers,
                "contexts": contexts,
                "ground_truths": ground_truths,
            }
        )
        local_judge = "/" not in self._config.ragas_llm_model
        judge_line = (
            "Судья: локальная модель, без запросов в OpenRouter."
            if local_judge
            else f"Судья: {self._config.ragas_llm_model}."
        )
        lines = [
            "✅ Evaluation завершен!",
            "",
            f"📊 Датасет: {self._config.langsmith_dataset}",
            f"📝 Примеров обработано: {len(questions)}",
            judge_line,
            "",
            "🎯 RAGAS Метрики:",
        ]
        for name in _METRIC_NAMES:
            values = scores.get(name) or []
            numbers = [_number(value) for value in values]
            valid = [value for value in numbers if value is not None]
            mean = sum(valid) / len(valid) if valid else None
            mark = _mark(mean)
            shown = f"{mean:.3f}" if mean is not None else "nan"
            lines.append(f"{mark} {_LABELS[name]}: {shown}")
            for index, run_id in enumerate(run_ids):
                score = numbers[index] if index < len(numbers) else None
                if score is None or not run_id:
                    continue
                client.create_feedback(
                    run_id=run_id,
                    key=name,
                    score=score,
                    comment=f"RAGAS metric: {name}",
                )
        return "\n".join(lines)

    def _run_dataset(self, client: Client) -> tuple | None:
        examples = list(client.list_examples(dataset_name=self._config.langsmith_dataset))
        questions: list[str] = []
        answers: list[str] = []
        contexts: list[list[str]] = []
        ground_truths: list[str] = []
        run_ids: list[str] = []
        for example in examples:
            question = str((example.inputs or {}).get("question", "")).strip()
            if not question:
                continue
            answer, documents = self._rag.answer_sync([HumanMessage(content=question)])
            questions.append(question)
            answers.append(answer)
            contexts.append([document.page_content for document in documents])
            outputs = example.outputs or {}
            ground_truths.append(str(outputs.get("answer") or outputs.get("ground_truth") or ""))
            run_ids.append("")
        if not questions:
            return None
        return questions, answers, contexts, ground_truths, run_ids


def _stored_experiment(client: Client, dataset: str) -> tuple | None:
    projects = [
        project
        for project in client.list_projects(reference_dataset_name=dataset)
        if str(project.name).startswith("rag-ragas-feedback")
    ]
    if not projects:
        return None
    examples = {
        str(example.id): example
        for example in client.list_examples(dataset_name=dataset)
    }
    for project in sorted(projects, key=lambda item: item.start_time, reverse=True):
        loaded = _rows(client, project.name, examples)
        if loaded is not None:
            return loaded
    return None


def _rows(client: Client, project_name: str, examples: dict) -> tuple | None:
    questions: list[str] = []
    answers: list[str] = []
    contexts: list[list[str]] = []
    ground_truths: list[str] = []
    run_ids: list[str] = []
    for run in client.list_runs(project_name=project_name, is_root=True):
        outputs = run.outputs or {}
        answer = outputs.get("answer")
        if not answer or run.error:
            continue
        example = examples.get(str(run.reference_example_id))
        example_outputs = example.outputs if example and example.outputs else {}
        questions.append(str((run.inputs or {}).get("question", "")))
        answers.append(str(answer))
        contexts.append(_contexts(outputs.get("documents") or []))
        ground_truths.append(str(example_outputs.get("answer", "")))
        run_ids.append(str(run.id))
    if not questions:
        return None
    return questions, answers, contexts, ground_truths, run_ids


def _scores_in_subprocess(payload: dict) -> dict[str, list]:
    with tempfile.NamedTemporaryFile(
        "w", suffix=".json", delete=False, encoding="utf-8"
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False)
        path = handle.name
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "assistant.evaluation", "score", path],
            check=False,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
        )
    finally:
        Path(path).unlink(missing_ok=True)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(detail[-500:] or "Не удалось посчитать метрики RAGAS")
    return json.loads(completed.stdout)


def _ragas_scores(payload: dict) -> dict[str, list]:
    # ragas вызывает nest_asyncio.apply() при импорте. На Python 3.14 это ломает
    # asyncio.timeout, и каждая метрика становится nan. В отдельном процессе цикл
    # не запущен, поэтому вложенный цикл не нужен.
    import nest_asyncio

    nest_asyncio.apply = lambda *args, **kwargs: None
    _allow_ragas_import()
    from datasets import Dataset
    from langchain_openai import ChatOpenAI
    from ragas import evaluate
    from assistant.embeddings import create_embeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerCorrectness,
        AnswerSimilarity,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

    config = Config()
    local_judge = "/" not in config.ragas_llm_model
    dataset = Dataset.from_dict(
        {
            "question": payload["questions"],
            "answer": payload["answers"],
            "contexts": payload["contexts"],
            "ground_truth": payload["ground_truths"],
        }
    )
    llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=config.ragas_llm_model,
            temperature=0,
            api_key="ollama" if local_judge else config.api_key,
            base_url=config.embedding_base_url if local_judge else config.base_url,
            timeout=600,
            max_tokens=400 if local_judge else 1600,
            extra_body=None if local_judge else {"reasoning": {"enabled": False}},
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        create_embeddings(
            config.ragas_embedding_provider,
            config.ragas_embedding_model,
            config,
        )
    )
    result = evaluate(
        dataset,
        metrics=[
            Faithfulness(),
            ResponseRelevancy(strictness=1),
            AnswerCorrectness(),
            AnswerSimilarity(),
            ContextRecall(),
            ContextPrecision(),
        ],
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(timeout=600, max_workers=1, max_wait=20, max_retries=1),
    )
    scores: dict[str, list] = {}
    for name in _METRIC_NAMES:
        try:
            raw_scores = result[name]
        except KeyError:
            scores[name] = []
            continue
        scores[name] = [_number(score) for score in raw_scores]
    return scores


def _contexts(documents: list) -> list[str]:
    contexts: list[str] = []
    for document in documents:
        if hasattr(document, "page_content"):
            contexts.append(document.page_content)
        elif isinstance(document, dict):
            contexts.append(str(document.get("page_content", document)))
        else:
            contexts.append(str(document))
    return contexts


def _number(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if math.isnan(number):
        return None
    return number


def _mark(score: float | None) -> str:
    if score is None:
        return "⚪"
    if score >= 0.8:
        return "🟢"
    if score >= 0.6:
        return "🟡"
    return "🔴"


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "score":
        payload = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
        json.dump(_ragas_scores(payload), sys.stdout, ensure_ascii=False)
        return
    raise SystemExit("Запускайте оценку командой бота /evaluate_dataset")


if __name__ == "__main__":
    main()
