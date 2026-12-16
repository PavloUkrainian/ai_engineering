"""
Модуль RAG-пайплайну (Retrieval-Augmented Generation) з верифікованими цитатами за chunk_id та контролем контексту.
Реалізує:
1. Контроль бюджету токенів на контекст (Token Budget).
2. Обов'язкове цитування джерел за точним ідентифікатором чанка `[chunk_id]` (із автоматичним резолвінгом метаданих документа й розділу та підтримкою legacy-формату `[Документ, Розділ]`).
3. Пороговий механізм відмови («У наданих документах немає цієї інформації») без галюцинацій.
4. Підтримку версій промптів (`rag_v1` та `rag_v2`).
"""

from dataclasses import dataclass, field, asdict
import logging
from pathlib import Path
import re
import time
from typing import List, Dict, Any, Optional, Tuple

from src.ingestion import count_tokens
from src.retriever import HybridRetriever, SearchMode
from src.vector_store import SearchResult
from src.client import BaseLLMClient, ProviderClient
from src.config import SamplingConfig, CONFIG_DETERMINISTIC

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path("prompts")
DEFAULT_TOKEN_BUDGET = 2000
DEFAULT_RELEVANCE_THRESHOLD = 0.35

REFUSAL_PHRASES = [
    "у наданих документах немає цієї інформації",
    "немає цієї інформації",
    "інформація відсутня",
    "у документах цього немає",
    "не можу відповісти",
    "не знаю"
]

CHUNK_ID_PATTERN = re.compile(r'\b([a-z0-9][a-z0-9_]*_(?:ch|fixed_)\d{3})\b', re.IGNORECASE)


@dataclass
class Citation:
    """Вилучене посилання на джерело з прив'язкою до точного chunk_id."""
    doc_title: str = ""
    section_title: str = ""
    chunk_id: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RAGResponse:
    """Уніфікована відповідь RAG-системи."""
    query: str
    answer: str
    citations: List[Citation] = field(default_factory=list)
    cited_chunk_ids: List[str] = field(default_factory=list)
    retrieved_chunk_ids: List[str] = field(default_factory=list)
    sources_used: List[str] = field(default_factory=list)
    is_refusal: bool = False
    context_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    prompt_version: str = "v2"
    context_text: str = ""
    is_mock: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["citations"] = [c.to_dict() for c in self.citations]
        return d


class ContextBuilder:
    """Конструктор контексту з контролем бюджету токенів та явними chunk_id."""

    def __init__(self, token_budget: int = DEFAULT_TOKEN_BUDGET):
        self.token_budget = token_budget

    def build_context(self, chunks: List[SearchResult]) -> Tuple[str, List[SearchResult], int]:
        """
        Формує структурований блок контексту для LLM із явним CHUNK_ID для кожного фрагмента,
        не перевищуючи жорсткий бюджет токенів.
        """
        formatted_blocks = []
        included_chunks = []
        current_tokens = 0

        for i, chunk in enumerate(chunks, 1):
            block = (
                f"[ДЖЕРЕЛО {i} | CHUNK_ID: {chunk.chunk_id}]:\n"
                f"chunk_id: {chunk.chunk_id}\n"
                f"Документ: {chunk.doc_title}\n"
                f"Розділ: {chunk.section_title}\n"
                f"Тип документа: {chunk.doc_type} | Дата версії: {chunk.version_date}\n"
                f"Зміст:\n{chunk.text}\n"
            )
            block_tokens = count_tokens(block)

            if current_tokens + block_tokens > self.token_budget:
                logger.info(
                    f"Досягнуто ліміт токенів контексту ({current_tokens}/{self.token_budget}). "
                    f"Чанк {chunk.chunk_id} пропущено."
                )
                break

            formatted_blocks.append(block)
            included_chunks.append(chunk)
            current_tokens += block_tokens

        full_context_str = "\n---\n".join(formatted_blocks)
        return full_context_str, included_chunks, current_tokens


def is_refusal_response(text: str) -> bool:
    """Перевіряє, чи є відповідь моделі стандартною відмовою «не знаю»."""
    if not text:
        return True
    lower = text.strip().lower()
    return any(phrase in lower for phrase in REFUSAL_PHRASES)


def extract_citations(
    text: str,
    chunk_lookup: Optional[Dict[str, SearchResult]] = None,
) -> List[Citation]:
    """
    Вилучає цитування з тексту відповіді:
    1) Основний надійний формат за ID чанка: `[chunk_id]` або `[chunk_id | Назва документа, Розділ]`
       (наприклад, `[icao_doc9303_p3_td1_ch002]`), резолвлячи точні `doc_title` та `section_title` із `chunk_lookup`.
    2) Fallback-підтримка текстового формату `[Назва документа, Розділ]` (для зворотної сумісності з агентом Кейсів 3–4).
    """
    citations: List[Citation] = []
    seen_chunk_ids = set()
    seen_pairs = set()
    lookup = chunk_lookup or {}

    # 1. Вилучення всіх квадратних дужок [...]
    bracket_blocks = re.findall(r'\[([^\]\n]+)\]', text)
    for raw_block in bracket_blocks:
        block = raw_block.strip()
        if not block or block.upper().startswith("ДЖЕРЕЛО"):
            continue
        # Ігноруємо числові масиви типу [-1, 5, 7, 9, ...] або [3, 5, 7, ...]
        if re.fullmatch(r'[\-\d,\s\.]+', block):
            continue
        # Ігноруємо службові маркери PII та user-feedback
        if block.upper().endswith("_REDACTED") or block.upper() == "TRAVEL-RULE-CHECK":
            continue

        # Перевіряємо, чи містить дужка chunk_id (один або кілька через кому/крапку з комою)
        cids_in_block = [m.lower() for m in CHUNK_ID_PATTERN.findall(block)]
        if cids_in_block:
            # Додатковий текстовий опис після '|' (якщо модель навела [chunk_id | Doc, Section])
            explicit_doc, explicit_sec = "", ""
            if "|" in block:
                after_pipe = block.split("|", 1)[1].strip()
                if "," in after_pipe:
                    d_part, s_part = after_pipe.rsplit(",", 1)
                    explicit_doc, explicit_sec = d_part.strip(), s_part.strip()
                else:
                    explicit_doc = after_pipe

            for cid in cids_in_block:
                if cid in seen_chunk_ids:
                    continue
                seen_chunk_ids.add(cid)
                if cid in lookup:
                    ch = lookup[cid]
                    citations.append(
                        Citation(
                            doc_title=ch.doc_title,
                            section_title=ch.section_title,
                            chunk_id=ch.chunk_id,
                        )
                    )
                    seen_pairs.add((ch.doc_title, ch.section_title))
                else:
                    doc_fallback = explicit_doc or cid.rsplit("_ch", 1)[0]
                    sec_fallback = explicit_sec or cid
                    citations.append(
                        Citation(
                            doc_title=doc_fallback,
                            section_title=sec_fallback,
                            chunk_id=cid,
                        )
                    )
            continue

        # 2. Fallback: формат [Назва документа, Розділ]
        if "," in block:
            # Використовуємо rsplit(',', 1), якщо в самій назві документа є коми (наприклад, "Blur, Glare, and Shadow, 1. Blur...")
            matched_chunk: Optional[SearchResult] = None
            for ch in lookup.values():
                if ch.doc_title.lower() in block.lower() and ch.section_title.lower() in block.lower():
                    matched_chunk = ch
                    break

            if matched_chunk is not None:
                if matched_chunk.chunk_id not in seen_chunk_ids:
                    seen_chunk_ids.add(matched_chunk.chunk_id)
                    seen_pairs.add((matched_chunk.doc_title, matched_chunk.section_title))
                    citations.append(
                        Citation(
                            doc_title=matched_chunk.doc_title,
                            section_title=matched_chunk.section_title,
                            chunk_id=matched_chunk.chunk_id,
                        )
                    )
                continue

            doc_part, sec_part = block.split(",", 1)
            doc_clean = doc_part.strip()
            sec_clean = sec_part.strip()
            if not doc_clean or not sec_clean:
                continue
            key = (doc_clean, sec_clean)
            if key not in seen_pairs:
                seen_pairs.add(key)
                citations.append(Citation(doc_title=doc_clean, section_title=sec_clean, chunk_id=""))

    return citations


class RAGPipeline:
    """Головний оркестратор RAG-системи."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm_client: Optional[BaseLLMClient] = None,
        sampling: SamplingConfig = CONFIG_DETERMINISTIC,
        token_budget: int = DEFAULT_TOKEN_BUDGET,
        relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD
    ):
        self.retriever = retriever
        self.llm_client = llm_client or ProviderClient()
        self.sampling = sampling
        self.context_builder = ContextBuilder(token_budget=token_budget)
        self.relevance_threshold = relevance_threshold

    def _load_prompt(self, version: str) -> str:
        """Завантажує промпт з каталогу prompts/."""
        fname = f"rag_{version}.txt" if not version.startswith("rag_") else f"{version}.txt"
        prompt_path = PROMPTS_DIR / fname
        if not prompt_path.exists():
            raise FileNotFoundError(f"Промпт не знайдено: {prompt_path}")
        return prompt_path.read_text(encoding="utf-8").strip()

    def answer(
        self,
        query: str,
        prompt_version: str = "v2",
        search_mode: SearchMode = SearchMode.HYBRID_RERANK,
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> RAGResponse:
        """
        Повний цикл RAG:
        1. Retrieval (Hybrid + Rerank).
        2. Перевірка порогової релевантності.
        3. Формування контексту в межах Token Budget.
        4. Генерація відповіді через LLM.
        5. Екстракція цитат та детекція відмов.
        """
        start_time = time.perf_counter()

        # 1. Пошук релевантних чанків
        chunks = self.retriever.search(
            query=query,
            mode=search_mode,
            top_k=top_k,
            filter_dict=filter_dict
        )

        # 2. Пороговий контроль (Stage 1 Retriever Gate):
        # Перевіряємо максимальну семантичну схожість (dense_score) серед знайдених чанків
        max_dense = max((c.dense_score for c in chunks if c.dense_score is not None), default=None)
        used_mock_emb = getattr(self.retriever.embedding_client, "last_query_was_mock", False)

        below_threshold = (
            max_dense is not None
            and not used_mock_emb
            and max_dense < self.relevance_threshold
        )
        if not chunks or below_threshold:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return RAGResponse(
                query=query,
                answer="У наданих документах немає цієї інформації.",
                citations=[],
                sources_used=[],
                is_refusal=True,
                context_tokens=0,
                total_tokens=0,
                latency_ms=round(latency_ms, 2),
                cost_usd=0.0,
                prompt_version=prompt_version,
                is_mock=False
            )

        # 3. Побудова контексту в межах ліміту токенів
        context_str, used_chunks, context_tokens = self.context_builder.build_context(chunks)
        chunk_lookup = {ch.chunk_id.lower(): ch for ch in used_chunks}
        retrieved_chunk_ids = [ch.chunk_id for ch in used_chunks]

        # 4. Завантаження системного промпту
        system_prompt = self._load_prompt(prompt_version)

        user_prompt = (
            f"КОНТЕКСТ З ДОКУМЕНТІВ:\n"
            f"{context_str}\n\n"
            f"ЗАПИТАННЯ КОРИСТУВАЧА:\n"
            f"{query}\n\n"
            f"Надай точну відповідь строго за правилами та обов'язково цитуй точні ідентифікатори чанків у квадратних дужках [chunk_id]."
        )

        # 5. Виклик моделі через клієнт
        llm_resp = self.llm_client.generate_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            sampling=self.sampling
        )

        answer_text = llm_resp.content.strip()

        # 6. Екстракція цитат за chunk_id (із автоматичним резолвінгом метаданих документа й розділу)
        citations = extract_citations(answer_text, chunk_lookup=chunk_lookup)
        cited_chunk_ids = [c.chunk_id for c in citations if c.chunk_id]
        sources_used = list({
            f"{c.chunk_id}: {c.doc_title} > {c.section_title}" if c.chunk_id else f"{c.doc_title} > {c.section_title}"
            for c in citations
        })
        if not sources_used and used_chunks:
            sources_used = [f"{ch.chunk_id}: {ch.doc_title} > {ch.section_title}" for ch in used_chunks]

        is_refusal = is_refusal_response(answer_text)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return RAGResponse(
            query=query,
            answer=answer_text,
            citations=citations,
            cited_chunk_ids=cited_chunk_ids,
            retrieved_chunk_ids=retrieved_chunk_ids,
            sources_used=sources_used,
            is_refusal=is_refusal,
            context_tokens=context_tokens,
            total_tokens=llm_resp.input_tokens + llm_resp.output_tokens,
            latency_ms=round(latency_ms, 2),
            cost_usd=llm_resp.cost_usd,
            prompt_version=prompt_version,
            context_text=context_str,
            is_mock=llm_resp.is_mock
        )
