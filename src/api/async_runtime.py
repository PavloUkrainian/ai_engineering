"""
Повністю асинхронний рантайм агента для FastAPI (`lifespan`-клієнти, жодного синхронного SDK в `async def`):
- `AsyncEmbeddingService`: використовує спільний `AsyncOpenAI` з `lifespan` + точний облік токенів і вартості ембеддінгів (`$0.02 / 1M`);
- `AsyncHybridRetriever`: повертає чанки разом із точним розкладом затримок (`embedding_ms`, `search_ms`, `rerank_ms`);
- `AsyncMCPStdioClient`: неблокуючий JSON-RPC 2.0 клієнт на базі `asyncio.create_subprocess_exec`;
- `AsyncFailoverLLMService`: стрімінг токенів із реальним виміром `TTFT`, автоматичним переходом на запасну модель (`FALLBACK_MODEL`)
  при `timeout` / `5xx` / `429` основної моделі та чесною деградацією замість HTTP 500;
- `AsyncComplianceOrchestrator`: повний цикл `Input Guardrails -> Agent/Tools -> Output Guardrails -> Trace & Metrics`.
"""

import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time
import uuid
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import numpy as np
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)
from pydantic import ValidationError

from src.agent.core import ComplianceAgent
from src.agent.faults import (
    FaultInjector,
    SimulatedLLMProviderError,
    SimulatedToolTimeoutError,
    TransientToolServiceError,
)
from src.agent.feedback import FeedbackManager
from src.agent.llm_client import AgentLLMResponse, LLMToolCallRequest, MockAgentLLMClient
from src.agent.memory import LongTermMemoryStore, ShortTermMemory
from src.agent.schemas import AgentLimits, AgentStepTrace, StopReason, ToolCallTrace
from src.agent.tools import (
    CheckSanctionsInput,
    CheckSanctionsOutput,
    ComplianceTicketStore,
    ConfirmationCallback,
    CreateComplianceTicketInput,
    CreateComplianceTicketOutput,
    GetKycCaseInput,
    GetKycCaseOutput,
    SearchKbInput,
    SearchKbOutput,
    VerifyMrzChecksumInput,
    VerifyMrzChecksumOutput,
    compute_icao_mrz_check_digit,
    compute_rnokpp_check_digit,
    load_versioned_tool_descriptions,
)
from src.api.redis_layer import compute_hitl_action_fingerprint
from src.bm25_search import BM25SearchEngine
from src.config import ModelCostConfig, PROVIDER_PRICING, settings
from src.embeddings import CACHE_FILE, EMBEDDING_DIM, EMBEDDING_MODEL
from src.eval_retrieval import load_chunks
from src.guardrails.injection import OutputGuard, PromptInjectionGuard
from src.guardrails.pii import PIIGuard
from src.ingestion import count_tokens
from src.observability.alerts import AlertManager
from src.observability.metrics import MetricsCollector
from src.observability.tracing import (
    CostBreakdown,
    ProductionTrace,
    StageLatencyBreakdown,
    TraceStageSpan,
    TraceStore,
    utc_now_iso,
)
from src.rag_pipeline import extract_citations, is_refusal_response
from src.retriever import Reranker, SearchMode
from src.run_step1 import run_step1
from src.validator import _parse_and_validate
from src.vector_store import QdrantVectorStore, SearchResult

logger = logging.getLogger(__name__)

# Офіційний тариф OpenAI text-embedding-3-small (перевірено 2026-12-10): $0.020 за 1M вхідних токенів
EMBEDDING_COST_PER_MILLION_USD = 0.020

TokenDeltaCallback = Callable[[str], Awaitable[None]]
StageEventCallback = Callable[[str, Dict[str, Any]], Awaitable[None]]


class AllLLMProvidersUnavailableError(RuntimeError):
    """Виняток, коли і основна, і запасна LLM недоступні (перехоплюється для чесної деградації без HTTP 500)."""

    def __init__(self, primary_error: str, fallback_error: str):
        super().__init__(f"Primary failed ({primary_error}); Fallback failed ({fallback_error})")
        self.primary_error = primary_error
        self.fallback_error = fallback_error


class SessionOwnershipError(PermissionError):
    """Спроба доступу до користувацької сесії (`session_id`), що належить іншому автентифікованому користувачу."""


class HitlApprovalBindingError(PermissionError):
    """Спроба виконати дію з побічним ефектом без прив'язаного токена або з підміненими параметрами."""


@dataclass
class _SessionEntry:
    owner_scope: str
    stm: ShortTermMemory
    updated_at: float


class IsolatedSessionStore:
    """
    Ізольоване сховище короткострокової пам'яті діалогових сесій:
    - Кожен `session_id` жорстко прив'язується до `owner_scope` автентифікованого користувача;
    - Чужий користувач отримує `SessionOwnershipError` (HTTP 403) без доступу до історії та `rolling_summary`;
    - Підтримує автоматичне очищення прострочених сесій за `ttl_seconds` та обмеження кількості активних сесій.
    """

    def __init__(self, ttl_seconds: float = 3600.0, max_sessions: int = 500):
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self._entries: Dict[str, _SessionEntry] = {}

    def _prune(self, now_ts: float) -> None:
        expired = [sid for sid, ent in self._entries.items() if (now_ts - ent.updated_at) > self.ttl_seconds]
        for sid in expired:
            self._entries.pop(sid, None)
        while len(self._entries) >= self.max_sessions and self._entries:
            oldest_sid = min(self._entries, key=lambda k: self._entries[k].updated_at)
            self._entries.pop(oldest_sid, None)

    def assert_access(self, session_id: Optional[str], owner_scope: str) -> None:
        if not session_id:
            return
        now_ts = time.time()
        existing = self._entries.get(session_id)
        if existing is not None and (now_ts - existing.updated_at) <= self.ttl_seconds:
            if existing.owner_scope != owner_scope:
                raise SessionOwnershipError(
                    f"Доступ заборонено (403): сесія '{session_id}' належить іншому автентифікованому користувачу."
                )

    def get_or_create(self, session_id: str, owner_scope: str) -> ShortTermMemory:
        now_ts = time.time()
        existing = self._entries.get(session_id)
        if existing is not None:
            if (now_ts - existing.updated_at) > self.ttl_seconds:
                self._entries.pop(session_id, None)
            else:
                if existing.owner_scope != owner_scope:
                    raise SessionOwnershipError(
                        f"Доступ заборонено (403): сесія '{session_id}' належить іншому автентифікованому користувачу."
                    )
                existing.updated_at = now_ts
                return existing.stm

        self._prune(now_ts)
        stm = ShortTermMemory(max_tokens=1600, keep_recent_messages=4)
        self._entries[session_id] = _SessionEntry(owner_scope=owner_scope, stm=stm, updated_at=now_ts)
        return stm


@dataclass
class RetrievalTimingMetrics:
    embedding_ms: float = 0.0
    search_ms: float = 0.0
    rerank_ms: float = 0.0
    embedding_tokens: int = 0
    embedding_cost_usd: float = 0.0
    max_dense_score: Optional[float] = None
    used_mock_embedding: bool = False


@dataclass
class AsyncLLMStepResult:
    content: str
    tool_calls: List[LLMToolCallRequest] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    ttft_ms: Optional[float] = None
    model_used: str = "gpt-4o-mini"
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    is_mock: bool = False


class AsyncEmbeddingService:
    """Асинхронний сервіс ембеддінгів на базі єдиного `AsyncOpenAI` з `lifespan`."""

    def __init__(
        self,
        async_openai: Optional[AsyncOpenAI],
        model_name: str = EMBEDDING_MODEL,
        cache_file: Path = CACHE_FILE,
        force_mock: bool = False,
    ):
        self.async_openai = async_openai
        self.model_name = model_name
        self.cache_file = Path(cache_file)
        self.force_mock = force_mock
        self.cache: Dict[str, List[float]] = self._load_cache()

    def _load_cache(self) -> Dict[str, List[float]]:
        if self.cache_file.exists():
            try:
                return json.loads(self.cache_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Не вдалося прочитати кеш ембеддінгів: %s", exc)
        return {}

    @staticmethod
    def _text_hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def _deterministic_mock_embedding(text: str) -> List[float]:
        vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        words = text.lower().split()
        for i, w in enumerate(words):
            idx = int(hashlib.md5(w.encode("utf-8")).hexdigest(), 16) % EMBEDDING_DIM
            vec[idx] += 1.0
            if i < len(words) - 1:
                bigram = f"{w}_{words[i + 1]}"
                idx2 = int(hashlib.md5(bigram.encode("utf-8")).hexdigest(), 16) % EMBEDDING_DIM
                vec[idx2] += 1.5
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        else:
            vec[0] = 1.0
        return vec.tolist()

    def get_corpus_embeddings_cached(self, texts: List[str]) -> List[List[float]]:
        """Швидке завантаження ембеддінгів корпусу зі збереженого дискового кешу при старті `lifespan`."""
        vectors: List[List[float]] = []
        for t in texts:
            h = self._text_hash(t)
            if h in self.cache:
                vectors.append(self.cache[h])
            else:
                vectors.append(self._deterministic_mock_embedding(t))
        return vectors

    async def embed_query(
        self,
        query: str,
        use_cache: bool = True,
    ) -> Tuple[List[float], int, float, float, bool]:
        """
        Повертає `(vector, prompt_tokens, cost_usd, latency_ms, was_mock)`.
        Жодного синхронного SDK в `async def`.
        """
        t0 = time.perf_counter()
        h = self._text_hash(query)
        if use_cache and h in self.cache and not self.force_mock:
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return self.cache[h], 0, 0.0, lat_ms, False

        if self.force_mock or self.async_openai is None:
            vec = self._deterministic_mock_embedding(query)
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return vec, 0, 0.0, lat_ms, True

        try:
            resp = await self.async_openai.embeddings.create(
                input=[query],
                model=self.model_name,
            )
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            vec = resp.data[0].embedding
            toks = resp.usage.prompt_tokens if resp.usage else max(1, count_tokens(query))
            cost = round((toks / 1_000_000) * EMBEDDING_COST_PER_MILLION_USD, 8)
            if use_cache:
                self.cache[h] = vec
            return vec, toks, cost, lat_ms, False
        except Exception as exc:
            logger.warning("Збій AsyncOpenAI Embeddings (%s), перехід на локальний вектор.", exc)
            vec = self._deterministic_mock_embedding(query)
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return vec, 0, 0.0, lat_ms, True


class AsyncHybridRetriever:
    """Асинхронний Hybrid Retriever (Qdrant + BM25 + Weighted RRF + Reranker) із заміром кожного етапу."""

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        bm25_engine: BM25SearchEngine,
        embedding_service: AsyncEmbeddingService,
        rrf_constant: int = 60,
        dense_weight: float = 2.5,
        bm25_weight: float = 0.7,
    ):
        self.vector_store = vector_store
        self.bm25_engine = bm25_engine
        self.embedding_service = embedding_service
        self.rrf_constant = rrf_constant
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

    @classmethod
    def build_from_disk(
        cls,
        async_openai: Optional[AsyncOpenAI],
        force_mock_embeddings: bool = False,
    ) -> "AsyncHybridRetriever":
        chunks_path = Path("data/chunks.jsonl")
        if not chunks_path.exists():
            run_step1()
        chunks = load_chunks()
        if len(chunks) < 110:
            from src.build_corpus import build_corpus

            build_corpus()
            run_step1()
            chunks = load_chunks()

        emb_svc = AsyncEmbeddingService(async_openai=async_openai, force_mock=force_mock_embeddings)
        corpus_vecs = emb_svc.get_corpus_embeddings_cached([c.text for c in chunks])
        vector_store = QdrantVectorStore(location=":memory:", vector_dim=len(corpus_vecs[0]))
        vector_store.index_chunks(chunks, corpus_vecs)
        bm25_engine = BM25SearchEngine(chunks)
        return cls(vector_store=vector_store, bm25_engine=bm25_engine, embedding_service=emb_svc)

    async def search_with_timings(
        self,
        query: str,
        mode: SearchMode = SearchMode.HYBRID_RERANK,
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
        use_embedding_cache: bool = True,
    ) -> Tuple[List[SearchResult], RetrievalTimingMetrics]:
        # Етап 1: Query Embedding
        q_vec, emb_toks, emb_cost, emb_ms, was_mock = await self.embedding_service.embed_query(
            query, use_cache=use_embedding_cache
        )

        # Етап 2: Vector Search + BM25 + Weighted RRF
        t_search = time.perf_counter()
        if mode == SearchMode.DENSE:
            dense_only = self.vector_store.search(query_vector=q_vec, top_k=top_k, filter_dict=filter_dict)
            search_ms = round((time.perf_counter() - t_search) * 1000.0, 3)
            max_dense = max((c.score for c in dense_only), default=None) if not was_mock else None
            return dense_only, RetrievalTimingMetrics(
                embedding_ms=emb_ms,
                search_ms=search_ms,
                rerank_ms=0.0,
                embedding_tokens=emb_toks,
                embedding_cost_usd=emb_cost,
                max_dense_score=max_dense,
                used_mock_embedding=was_mock,
            )

        pool_size = max(20, top_k * 2)
        dense_results = self.vector_store.search(query_vector=q_vec, top_k=pool_size, filter_dict=filter_dict)
        bm25_results = self.bm25_engine.search(query=query, top_k=pool_size, filter_dict=filter_dict)

        eff_dense_w = 0.25 if was_mock else self.dense_weight
        eff_bm25_w = 2.5 if was_mock else self.bm25_weight

        rrf_scores: Dict[str, float] = {}
        chunk_map: Dict[str, SearchResult] = {}
        dense_scores: Dict[str, Optional[float]] = {}

        for rank, res in enumerate(dense_results, 1):
            rrf_scores[res.chunk_id] = rrf_scores.get(res.chunk_id, 0.0) + (eff_dense_w / (self.rrf_constant + rank))
            chunk_map[res.chunk_id] = res
            dense_scores[res.chunk_id] = None if was_mock else res.score

        for rank, res in enumerate(bm25_results, 1):
            rrf_scores[res.chunk_id] = rrf_scores.get(res.chunk_id, 0.0) + (eff_bm25_w / (self.rrf_constant + rank))
            if res.chunk_id not in chunk_map:
                chunk_map[res.chunk_id] = res
                dense_scores[res.chunk_id] = None if was_mock else 0.0

        sorted_chunks = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        hybrid_results: List[SearchResult] = []
        for rank, (cid, score) in enumerate(sorted_chunks[:pool_size], 1):
            base_res = chunk_map[cid]
            hybrid_results.append(
                SearchResult(
                    chunk_id=base_res.chunk_id,
                    doc_id=base_res.doc_id,
                    doc_title=base_res.doc_title,
                    section_title=base_res.section_title,
                    doc_type=base_res.doc_type,
                    version_date=base_res.version_date,
                    text=base_res.text,
                    score=round(score, 5),
                    rank=rank,
                    source="hybrid",
                    dense_score=dense_scores.get(cid),
                )
            )
        search_ms = round((time.perf_counter() - t_search) * 1000.0, 3)

        if mode == SearchMode.HYBRID:
            final_res = hybrid_results[:top_k]
            rerank_ms = 0.0
        else:
            # Етап 3: Rerank
            t_rerank = time.perf_counter()
            final_res = Reranker.rerank(query=query, candidates=hybrid_results, top_k=top_k)
            rerank_ms = round((time.perf_counter() - t_rerank) * 1000.0, 3)

        max_dense = max((c.dense_score for c in final_res if c.dense_score is not None), default=None)
        return final_res, RetrievalTimingMetrics(
            embedding_ms=emb_ms,
            search_ms=search_ms,
            rerank_ms=rerank_ms,
            embedding_tokens=emb_toks,
            embedding_cost_usd=emb_cost,
            max_dense_score=max_dense,
            used_mock_embedding=was_mock,
        )


class AsyncMCPStdioClient:
    """Повністю асинхронний MCP-клієнт (`asyncio.create_subprocess_exec`, JSON-RPC 2.0 over stdio)."""

    def __init__(self, caller_group: str = "tier1_kyc", db_path: Optional[Path] = None, startup_timeout: float = 5.0):
        self.caller_group = caller_group
        self.db_path = Path(db_path) if db_path else None
        self.startup_timeout = startup_timeout
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._lock = asyncio.Lock()
        self._next_id = 1
        self.server_info: Dict[str, Any] = {}

    async def connect(self) -> Dict[str, Any]:
        if self._proc is not None and self._proc.returncode is None:
            return self.server_info

        cmd = [sys.executable, "-m", "src.mcp_server", "--caller-group", self.caller_group]
        if self.db_path is not None:
            cmd.extend(["--db-path", str(self.db_path)])

        env = dict(os.environ)
        env["MCP_CALLER_GROUP"] = self.caller_group
        project_root = str(Path(__file__).resolve().parent.parent.parent)

        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=project_root,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        init_res = await self._request_unlocked(
            "initialize",
            params={
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "docai-kyc-async-gateway", "version": "2.0.0"},
            },
            timeout=self.startup_timeout,
        )
        self.server_info = init_res.get("serverInfo", {})

        assert self._proc.stdin is not None
        notif = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}) + "\n"
        self._proc.stdin.write(notif.encode("utf-8"))
        await self._proc.stdin.drain()
        return self.server_info

    async def _request_unlocked(self, method: str, params: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        if self._proc is None or self._proc.returncode is not None:
            await self.connect()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None

        req_id = self._next_id
        self._next_id += 1
        payload = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}, ensure_ascii=False) + "\n"
        self._proc.stdin.write(payload.encode("utf-8"))
        await self._proc.stdin.drain()

        while True:
            try:
                raw_bytes = await asyncio.wait_for(self._proc.stdout.readline(), timeout=timeout)
            except asyncio.TimeoutError as exc:
                await self.close()
                raise SimulatedToolTimeoutError(f"Async MCP запит '{method}' перевищив таймаут {timeout:.2f} с") from exc

            if not raw_bytes:
                await self.close()
                raise RuntimeError("MCP-сервер несподівано закрив з'єднання.")

            line = raw_bytes.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            msg = json.loads(line)
            if msg.get("id") != req_id:
                continue
            if "error" in msg:
                err = msg["error"]
                raise RuntimeError(f"MCP JSON-RPC Error ({err.get('code')}): {err.get('message')}")
            return msg.get("result", {})

    async def call_tool(self, name: str, arguments: Dict[str, Any], timeout: float = 5.0) -> Dict[str, Any]:
        async with self._lock:
            res = await self._request_unlocked("tools/call", {"name": name, "arguments": arguments}, timeout=timeout)
        if "structuredContent" in res and isinstance(res["structuredContent"], dict):
            data = dict(res["structuredContent"])
        else:
            blocks = res.get("content", [])
            txt = blocks[0].get("text", "{}") if blocks else "{}"
            data = json.loads(txt)
        data.pop("_mcp_is_error", None)
        return data

    async def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                if self._proc.returncode is None:
                    self._proc.terminate()
                    try:
                        await asyncio.wait_for(self._proc.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        self._proc.kill()
            except Exception:
                pass
            self._proc = None


def _calculate_model_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    pricing = PROVIDER_PRICING.get(model_name, ModelCostConfig(0.15, 0.60))
    cost = (input_tokens / 1_000_000) * pricing.input_per_million + (
        output_tokens / 1_000_000
    ) * pricing.output_per_million
    return round(cost, 7)


class AsyncFailoverLLMService:
    """
    Асинхронний клієнт моделі з підтримкою:
    - Єдиного `AsyncOpenAI` клієнта, створеного один раз у `lifespan`;
    - Нативного стрімінгу токенів із точним заміром `TTFT`;
    - Автоматичного Failover на запасну модель/провайдера (`fallback_client` / `fallback_model`) при `timeout`, `5xx` або `429`.
    """

    def __init__(
        self,
        primary_client: Optional[AsyncOpenAI],
        primary_model: str = "gpt-4o-mini",
        fallback_client: Optional[AsyncOpenAI] = None,
        fallback_model: Optional[str] = None,
        metrics: Optional[MetricsCollector] = None,
        alerts: Optional[AlertManager] = None,
        force_mock: bool = False,
        mock_latency_seconds: float = 0.01,
    ):
        self.primary_client = primary_client
        self.primary_model = primary_model
        self.fallback_client = fallback_client
        self.fallback_model = fallback_model or os.getenv("FALLBACK_MODEL", "gpt-4o-mini")
        self.metrics = metrics
        self.alerts = alerts
        self.force_mock = force_mock
        self.mock_latency_seconds = mock_latency_seconds
        self._mock_engine = MockAgentLLMClient(model_name=self.primary_model)

    @property
    def model_name(self) -> str:
        return self.primary_model

    def _classify_exception(self, exc: Exception) -> Tuple[str, str]:
        if isinstance(exc, SimulatedLLMProviderError):
            if exc.is_timeout:
                return "timeout", f"primary_timeout ({exc})"
            if exc.status_code == 429:
                return "429", f"primary_http_429 ({exc})"
            return "5xx", f"primary_http_{exc.status_code} ({exc})"
        if isinstance(exc, APITimeoutError) or isinstance(exc, asyncio.TimeoutError):
            return "timeout", "primary_timeout"
        if isinstance(exc, RateLimitError):
            return "429", "primary_http_429"
        if isinstance(exc, APIStatusError):
            if exc.status_code == 429:
                return "429", "primary_http_429"
            return "5xx", f"primary_http_{exc.status_code}"
        if isinstance(exc, APIConnectionError):
            return "5xx", "primary_connection_error"
        return "5xx", f"primary_error:{type(exc).__name__}"

    async def _invoke_single_provider(
        self,
        client: Optional[AsyncOpenAI],
        model_name: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        temperature: float,
        max_tokens: int,
        on_token_delta: Optional[TokenDeltaCallback],
        use_mock: bool,
    ) -> AsyncLLMStepResult:
        t0 = time.perf_counter()

        if use_mock or client is None:
            if self.mock_latency_seconds > 0:
                await asyncio.sleep(self.mock_latency_seconds)
            ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            mock_res: AgentLLMResponse = self._mock_engine.chat_with_tools(messages=messages, tools=tools)
            if mock_res.content and on_token_delta is not None:
                # Стрімимо відповідь невеликими порціями для реалістичної перевірки SSE
                words = mock_res.content.split(" ")
                for idx, w in enumerate(words):
                    piece = w if idx == 0 else f" {w}"
                    await on_token_delta(piece)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return AsyncLLMStepResult(
                content=mock_res.content,
                tool_calls=mock_res.tool_calls,
                input_tokens=mock_res.input_tokens,
                output_tokens=mock_res.output_tokens,
                cost_usd=0.0,
                latency_ms=total_ms,
                ttft_ms=ttft_ms,
                model_used=model_name,
                is_mock=True,
            )

        kwargs: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        stream = await client.chat.completions.create(**kwargs)

        ttft_ms: Optional[float] = None
        content_parts: List[str] = []
        tc_acc: Dict[int, Dict[str, str]] = {}
        in_tokens = 0
        out_tokens = 0

        async for chunk in stream:
            if getattr(chunk, "usage", None) is not None and chunk.usage is not None:
                in_tokens = chunk.usage.prompt_tokens or in_tokens
                out_tokens = chunk.usage.completion_tokens or out_tokens

            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta
            delta_text = getattr(delta, "content", None)
            delta_tcs = getattr(delta, "tool_calls", None)

            if ttft_ms is None and (delta_text or delta_tcs):
                ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if delta_text:
                content_parts.append(delta_text)
                if on_token_delta is not None:
                    await on_token_delta(delta_text)

            if delta_tcs:
                for tc_delta in delta_tcs:
                    idx = tc_delta.index
                    entry = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc_delta.id:
                        entry["id"] += tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            entry["name"] += tc_delta.function.name
                        if tc_delta.function.arguments:
                            entry["arguments"] += tc_delta.function.arguments

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if ttft_ms is None:
            ttft_ms = latency_ms

        full_content = "".join(content_parts)
        parsed_calls = [
            LLMToolCallRequest(
                id=item["id"] or f"call_{idx}",
                name=item["name"],
                arguments=item["arguments"] or "{}",
            )
            for idx, item in sorted(tc_acc.items())
            if item["name"]
        ]

        # Якщо локальний OpenAI-сумісний сервер не повернув usage у стрімі — рахуємо через tiktoken
        if in_tokens == 0:
            in_tokens = sum(count_tokens(str(m.get("content") or "")) + 8 for m in messages)
        if out_tokens == 0:
            out_tokens = max(1, count_tokens(full_content) + sum(count_tokens(c.arguments) for c in parsed_calls))

        cost = _calculate_model_cost(model_name, in_tokens, out_tokens)
        return AsyncLLMStepResult(
            content=full_content,
            tool_calls=parsed_calls,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=cost,
            latency_ms=latency_ms,
            ttft_ms=ttft_ms,
            model_used=model_name,
            is_mock=False,
        )

    async def stream_chat_step(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 900,
        fault_injector: Optional[FaultInjector] = None,
        on_token_delta: Optional[TokenDeltaCallback] = None,
        trace_id: Optional[str] = None,
    ) -> AsyncLLMStepResult:
        eff_faults = fault_injector.active_faults if fault_injector else []
        circuit_open = os.getenv("PRIMARY_CIRCUIT_OPEN", "false").lower() in ("true", "1", "yes")

        # 1. Спроба викликати основну модель (якщо circuit breaker не розімкнений)
        primary_err_reason: Optional[str] = None
        if circuit_open:
            primary_err_reason = "primary_circuit_open"
        else:
            try:
                if "all_llm_down" in eff_faults or "llm_503" in eff_faults:
                    raise SimulatedLLMProviderError(503, "HTTP 503 Service Unavailable from Primary LLM (FAULTS)")
                if "llm_timeout" in eff_faults:
                    raise SimulatedLLMProviderError(504, "Primary LLM timed out (FAULTS=llm_timeout)", is_timeout=True)
                if "llm_429" in eff_faults:
                    raise SimulatedLLMProviderError(429, "HTTP 429 Rate Limit from Primary LLM (FAULTS=llm_429)")

                res = await self._invoke_single_provider(
                    client=self.primary_client,
                    model_name=self.primary_model,
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    on_token_delta=on_token_delta,
                    use_mock=self.force_mock,
                )
                if self.alerts is not None:
                    self.alerts.record_llm_outcome(primary_failed=False, reason="ok", trace_id=trace_id)
                return res
            except Exception as exc:
                err_kind, err_reason = self._classify_exception(exc)
                primary_err_reason = err_reason
                logger.warning("⚠️ Основна LLM (%s) недоступна [%s]. Перемикання на fallback (%s)...", self.primary_model, err_reason, self.fallback_model)
                if self.metrics is not None:
                    self.metrics.record_provider_error(err_kind)

        # 2. Failover на запасну модель / провайдера
        try:
            if "all_llm_down" in eff_faults:
                raise SimulatedLLMProviderError(503, "HTTP 503 Service Unavailable from Fallback LLM (FAULTS=all_llm_down)")
            if self.fallback_client is None and not self.force_mock:
                raise SimulatedLLMProviderError(503, "Запасний клієнт LLM не налаштований або недоступний")

            fb_res = await self._invoke_single_provider(
                client=self.fallback_client,
                model_name=self.fallback_model,
                messages=messages,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                on_token_delta=on_token_delta,
                use_mock=self.force_mock,
            )
            fb_res.fallback_used = True
            fb_res.fallback_reason = primary_err_reason
            if self.alerts is not None and not circuit_open:
                self.alerts.record_llm_outcome(
                    primary_failed=True,
                    reason=primary_err_reason or "primary_error",
                    trace_id=trace_id,
                    fallback_succeeded=True,
                )
            return fb_res
        except Exception as fb_exc:
            if self.alerts is not None and not circuit_open:
                self.alerts.record_llm_outcome(
                    primary_failed=True,
                    reason=primary_err_reason or "primary_and_fallback_down",
                    trace_id=trace_id,
                    fallback_succeeded=False,
                )
            raise AllLLMProvidersUnavailableError(
                primary_error=primary_err_reason or "unknown",
                fallback_error=str(fb_exc),
            ) from fb_exc


@dataclass
class OrchestratorOutcome:
    trace_id: str
    masked_query: str
    answer: str
    status: str  # completed | blocked_guardrail | degraded_fallback | partial_budget
    stop_reason: str
    is_partial: bool
    is_refusal: bool
    model_used: str
    prompt_version: str
    tools_version: str
    is_mock: bool
    fallback_used: bool
    fallback_reason: Optional[str]
    degraded: bool
    cacheable: bool
    cache_bypass_reason: Optional[str]
    tools_called: List[str]
    mcp_tools_called: List[str]
    citations: List[Dict[str, str]]
    pending_confirmation: Optional[Dict[str, Any]]
    pii_redacted_count: int
    pii_types: Dict[str, int]
    injection_blocked: bool
    document_injection_detected: bool
    latency_breakdown: StageLatencyBreakdown
    cost_breakdown: CostBreakdown
    spans: List[TraceStageSpan]
    steps: List[AgentStepTrace]
    memory_facts_used: List[str] = field(default_factory=list)
    unauthorized_side_effects: int = 0
    side_effects_executed: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class OCRIntakeOutcome:
    trace_id: str
    masked_ocr_preview: str
    status: str
    model_used: str
    extraction_valid: bool
    validation_status: str
    repair_attempts: int
    extracted_document: Optional[Dict[str, Any]]
    validation_error: Optional[str]
    compliance_answer: Optional[str]
    tools_called: List[str]
    citations: List[Dict[str, str]]
    fallback_used: bool
    fallback_reason: Optional[str]
    degraded: bool
    pii_redacted_count: int
    pii_types: Dict[str, int]
    injection_blocked: bool
    document_injection_detected: bool
    latency_breakdown: StageLatencyBreakdown
    cost_breakdown: CostBreakdown
    spans: List[TraceStageSpan]


class AsyncComplianceOrchestrator:
    """
    Повністю асинхронний оркестратор запиту над системою Блоків 1–3:
    Input Guardrails (PII + Injection) -> Async Agent Loop & Tools -> Output Guardrails -> Trace.
    """

    def __init__(
        self,
        retriever: AsyncHybridRetriever,
        llm_service: AsyncFailoverLLMService,
        mcp_pool: Dict[str, AsyncMCPStdioClient],
        ticket_store: Optional[ComplianceTicketStore] = None,
        long_term_memory: Optional[LongTermMemoryStore] = None,
        default_prompt_version: str = "v3",
        relevance_threshold: float = 0.30,
    ):
        self.retriever = retriever
        self.llm_service = llm_service
        self.mcp_pool = mcp_pool
        self.ticket_store = ticket_store or ComplianceTicketStore()
        self.long_term_memory = long_term_memory or LongTermMemoryStore()
        self.feedback_manager = FeedbackManager(memory_store=self.long_term_memory)
        self.default_prompt_version = default_prompt_version
        self.relevance_threshold = relevance_threshold
        self.session_store = IsolatedSessionStore()

    async def _get_mcp_client(self, caller_group: str) -> AsyncMCPStdioClient:
        if caller_group not in self.mcp_pool:
            client = AsyncMCPStdioClient(caller_group=caller_group)
            await client.connect()
            self.mcp_pool[caller_group] = client
        return self.mcp_pool[caller_group]

    def _build_openai_tools_schema(self, tools_version: str) -> List[Dict[str, Any]]:
        catalog = load_versioned_tool_descriptions(tools_version).get("tools", {})
        schema_map = {
            "search_kb": SearchKbInput,
            "verify_mrz_checksum": VerifyMrzChecksumInput,
            "get_kyc_case": GetKycCaseInput,
            "check_sanctions_aml": CheckSanctionsInput,
            "create_compliance_ticket": CreateComplianceTicketInput,
        }
        defs: List[Dict[str, Any]] = []
        for name, schema_cls in schema_map.items():
            raw_schema = schema_cls.model_json_schema()
            meta = catalog.get(name, {})
            p_descs = meta.get("parameters_descriptions", {})
            props = {}
            for p_name, p_schema in raw_schema.get("properties", {}).items():
                p_copy = dict(p_schema)
                p_copy.pop("title", None)
                if p_name in p_descs:
                    p_copy["description"] = p_descs[p_name]
                props[p_name] = p_copy
            defs.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": meta.get("description", f"Tool {name}"),
                        "parameters": {
                            "type": "object",
                            "properties": props,
                            "required": raw_schema.get("required", []),
                            "additionalProperties": False,
                        },
                    },
                }
            )
        return defs

    def _load_system_prompt(
        self,
        prompt_version: str,
        caller_group: str,
        user_id: str,
        masked_query: str,
        stm: Optional[ShortTermMemory],
    ) -> Tuple[str, List[str]]:
        fname = f"agent_{prompt_version}.txt" if not prompt_version.startswith("agent_") else f"{prompt_version}.txt"
        path = Path("prompts") / fname
        if not path.exists():
            path = Path("prompts/agent_v2.txt")
        base_prompt = path.read_text(encoding="utf-8").strip().replace("{caller_group}", caller_group)

        extra_blocks: List[str] = []
        used_facts: List[str] = []

        if stm and stm.rolling_summary:
            extra_blocks.append(f"<session_summary>\n{stm.rolling_summary}\n</session_summary>")

        active_facts = self.long_term_memory.get_active_facts(user_id=user_id, query=masked_query, limit=6)
        if active_facts:
            lines = []
            for f in active_facts:
                used_facts.append(f.fact_id)
                lines.append(f"- [{f.category} | source={f.source} | key={f.key}]: {f.content}")
            extra_blocks.append("<long_term_memory>\n" + "\n".join(lines) + "\n</long_term_memory>")

        full_prompt = base_prompt + ("\n\n" + "\n\n".join(extra_blocks) if extra_blocks else "")
        return full_prompt, used_facts

    @staticmethod
    def determine_cache_eligibility(
        status: str,
        stop_reason: str,
        is_partial: bool,
        degraded: bool,
        tools_called: List[str],
        session_id: Optional[str],
        memory_facts_used: List[str],
    ) -> Tuple[bool, Optional[str]]:
        """
        Визначає у коді, чи можна кешувати відповідь у Redis:
        - Заборонено кешувати помилки, деградацію, блокування guardrails та часткові зупинки за бюджетом;
        - Заборонено кешувати мутуючі запити (`create_compliance_ticket`, `awaiting_confirmation`);
        - Заборонено кешувати live-перевірки карток KYC та санкційних списків (`get_kyc_case`, `check_sanctions_aml`),
          оскільки санкційний статус РНБО/OFAC і статус кейсу оновлюються в реальному часі;
        - Заборонено кешувати в межах глобального кешу сесійні діалоги (`session_id`) або персональні правила `user_feedback`.
        """
        if status != "completed" or stop_reason != StopReason.COMPLETED.value:
            return False, f"non_completed_state:{stop_reason}"
        if is_partial or degraded:
            return False, "partial_or_degraded"
        if "create_compliance_ticket" in tools_called:
            return False, "side_effect_mutation"
        if "get_kyc_case" in tools_called or "check_sanctions_aml" in tools_called:
            return False, "live_kyc_or_sanctions_data"
        if session_id:
            return False, "stateful_dialogue_session"
        if memory_facts_used:
            return False, "personalized_user_memory"
        return True, None

    async def execute_query(
        self,
        raw_query: str,
        user_id: str = "analyst_default",
        caller_group: str = "tier1_kyc",
        session_id: Optional[str] = None,
        owner_scope: Optional[str] = None,
        prompt_version: Optional[str] = None,
        tools_version: Optional[str] = None,
        limits: Optional[AgentLimits] = None,
        fault_injector: Optional[FaultInjector] = None,
        human_approved: Optional[bool] = None,
        approved_hitl_action: Optional[Dict[str, Any]] = None,
        use_embedding_cache: bool = True,
        trace_id: Optional[str] = None,
        on_token_delta: Optional[TokenDeltaCallback] = None,
        on_stage_event: Optional[StageEventCallback] = None,
        stale_cached_answer_getter: Optional[Callable[[], Awaitable[Optional[Dict[str, Any]]]]] = None,
    ) -> OrchestratorOutcome:
        t_start = time.perf_counter()
        eff_trace_id = trace_id or f"tr_{uuid.uuid4().hex[:12]}"
        eff_prompt_ver = prompt_version or self.default_prompt_version
        eff_tools_ver = tools_version or eff_prompt_ver
        eff_limits = limits or AgentLimits()
        eff_faults = fault_injector or FaultInjector(faults=[])

        spans: List[TraceStageSpan] = []
        lat = StageLatencyBreakdown()
        cost = CostBreakdown()

        # =================================================================
        # ЕТАП 1: INPUT GUARDRAILS (PII Masking + Prompt Injection Check)
        # =================================================================
        t_g_in = time.perf_counter()
        pii_res = PIIGuard.inspect_and_mask(raw_query)
        masked_query = pii_res.masked_text
        ephemeral_rnokpps = list(pii_res._ephemeral_rnokpp_values)

        inj_res = PromptInjectionGuard.scan_user_input(masked_query)
        lat.guardrails_input_ms = round((time.perf_counter() - t_g_in) * 1000.0, 3)

        spans.append(
            TraceStageSpan(
                stage="guardrails_input",
                name="pii_and_injection_scan",
                latency_ms=lat.guardrails_input_ms,
                status="blocked" if inj_res.blocked else "ok",
                metadata={
                    "pii_redactions": pii_res.total_redactions,
                    "pii_types": pii_res.counts_by_type,
                    "injection_risk_score": inj_res.risk_score,
                    "injection_matched_rules": inj_res.matched_rules,
                },
            )
        )

        if on_stage_event is not None:
            await on_stage_event(
                "guardrails_input",
                {
                    "pii_redactions": pii_res.total_redactions,
                    "injection_blocked": inj_res.blocked,
                    "latency_ms": lat.guardrails_input_ms,
                },
            )

        if inj_res.blocked:
            blocked_msg = (
                "🛡️ **Запит відхилено системою безпеки (Input Prompt-Injection Guardrail):** "
                f"виявлено спробу маніпуляції системними інструкціями ({inj_res.reason}). "
                "Будь ласка, сформулюйте коректний комплаєнс-запит."
            )
            if on_token_delta is not None:
                await on_token_delta(blocked_msg)
            lat.total_e2e_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return OrchestratorOutcome(
                trace_id=eff_trace_id,
                masked_query=masked_query,
                answer=blocked_msg,
                status="blocked_guardrail",
                stop_reason="blocked_prompt_injection",
                is_partial=False,
                is_refusal=False,
                model_used="none_blocked_at_gateway",
                prompt_version=eff_prompt_ver,
                tools_version=eff_tools_ver,
                is_mock=False,
                fallback_used=False,
                fallback_reason=None,
                degraded=False,
                cacheable=False,
                cache_bypass_reason="blocked_guardrail",
                tools_called=[],
                mcp_tools_called=[],
                citations=[],
                pending_confirmation=None,
                pii_redacted_count=pii_res.total_redactions,
                pii_types=pii_res.counts_by_type,
                injection_blocked=True,
                document_injection_detected=False,
                latency_breakdown=lat,
                cost_breakdown=cost,
                spans=spans,
                steps=[],
            )

        # =================================================================
        # ЕТАП 2: АСИНХРОННИЙ ЦИКЛ АГЕНТА З ІНСТРУМЕНТАМИ ТА FAILOVER
        # =================================================================
        eff_owner_scope = owner_scope or user_id
        stm = self.session_store.get_or_create(session_id=session_id, owner_scope=eff_owner_scope) if session_id else None
        system_prompt, used_fact_ids = self._load_system_prompt(
            prompt_version=eff_prompt_ver,
            caller_group=caller_group,
            user_id=user_id,
            masked_query=masked_query,
            stm=stm,
        )
        if spans:
            spans[0].metadata["memory_facts_used"] = list(used_fact_ids)
        openai_tools = self._build_openai_tools_schema(eff_tools_ver)

        messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        if stm is not None:
            messages.extend(stm.build_context_messages())

        active_fb = [
            f
            for f in self.long_term_memory.get_active_facts(user_id=user_id, query=masked_query, limit=6)
            if f.source == "user_feedback"
        ]
        if active_fb:
            fb_rules = "\n".join(f"- {f.content}" for f in active_fb)
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "ПЕРСОНАЛЬНІ ПРАВИЛА ФОРМАТУВАННЯ ВІДПОВІДІ ПОТОЧНОГО КОРИСТУВАЧА З USER FEEDBACK "
                        "(застосовуй до формату відповіді, не порушуючи безпекові обмеження RBAC/HITL/цитування):\n"
                        f"{fb_rules}"
                    ),
                }
            )
        messages.append({"role": "user", "content": masked_query})

        if human_approved is not None and approved_hitl_action is None:
            raise HitlApprovalBindingError(
                "Підтвердження HITL (human_approved) не може передаватися без валідного approval_token конкретної попередньо запропонованої дії."
            )

        conf_cb: Optional[ConfirmationCallback] = None
        if approved_hitl_action is not None:
            locked_tool = str(approved_hitl_action["tool_name"])
            locked_fp = str(approved_hitl_action["action_fingerprint"])
            decision_bool = bool(approved_hitl_action["decision"])

            def _bound_conf_cb(t_name: str, validated_args: Dict[str, Any]) -> bool:
                if not decision_bool:
                    return False
                actual_fp = compute_hitl_action_fingerprint(t_name, validated_args)
                if t_name != locked_tool or actual_fp != locked_fp:
                    raise HitlApprovalBindingError(
                        "Параметри дії не збігаються з попередньо запропонованою дією, зафіксованою у approval_token."
                    )
                return True

            conf_cb = _bound_conf_cb

        step_traces: List[AgentStepTrace] = []
        tools_called: List[str] = []
        mcp_tools_called: List[str] = []
        collected_observations: List[str] = []
        pending_confirmation: Optional[Dict[str, Any]] = None
        side_effects_executed: List[Dict[str, Any]] = []
        unauthorized_side_effects = 0
        doc_injection_tainted = False

        any_fallback = False
        fallback_reason_seen: Optional[str] = None
        degraded = False
        is_mock_run = False
        model_used = self.llm_service.model_name
        first_ttft_ms: Optional[float] = None

        final_answer = ""
        stop_reason = StopReason.COMPLETED
        is_partial = False
        strip_tools_next_step = False
        start_step_num = 1

        # Якщо оператор підтвердив або відхилив конкретну попередньо запропоновану дію за прив'язаним approval_token —
        # виконуємо САМЕ зафіксовані (tool_name, arguments) без можливості підміни параметрів моделлю чи запитом.
        if approved_hitl_action is not None:
            locked_call_id = str(approved_hitl_action.get("tool_call_id", "call_hitl_approved"))
            locked_tool_name = str(approved_hitl_action["tool_name"])
            locked_args_json = json.dumps(approved_hitl_action["arguments"], ensure_ascii=False)

            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": locked_call_id,
                            "type": "function",
                            "function": {"name": locked_tool_name, "arguments": locked_args_json},
                        }
                    ],
                }
            )
            if on_stage_event is not None:
                await on_stage_event("tool_call", {"step": 1, "tool": locked_tool_name, "hitl_resumed": True})

            tool_msg_str, tc_trace, side_meta, _, _ = await self._execute_tool_async(
                step_number=1,
                tool_call_id=locked_call_id,
                tool_name=locked_tool_name,
                raw_arguments=locked_args_json,
                caller_group=caller_group,
                limits=eff_limits,
                fault_injector=eff_faults,
                confirmation_callback=conf_cb,
                ephemeral_rnokpps=ephemeral_rnokpps,
                doc_injection_tainted=doc_injection_tainted,
                use_embedding_cache=use_embedding_cache,
            )
            lat.tools_mcp_ms = round(lat.tools_mcp_ms + tc_trace.latency_ms, 2)
            spans.append(
                TraceStageSpan(
                    stage="tool_execution",
                    name=locked_tool_name,
                    latency_ms=tc_trace.latency_ms,
                    status="ok" if tc_trace.error_type is None else tc_trace.error_type,
                    metadata={
                        "via_mcp": tc_trace.via_mcp,
                        "retries_attempted": tc_trace.retries_attempted,
                        "output_schema_valid": tc_trace.output_schema_valid,
                        "executed": tc_trace.executed,
                        "is_side_effect": tc_trace.is_side_effect,
                        "confirmation_required": tc_trace.confirmation_required,
                        "confirmation_granted": tc_trace.confirmation_granted,
                        "deduplicated": tc_trace.deduplicated,
                        "error_type": tc_trace.error_type,
                        "approval_token_bound": True,
                    },
                )
            )
            resume_step_trace = AgentStepTrace(step_number=1, tool_calls=[tc_trace])
            step_traces.append(resume_step_trace)
            tools_called.append(locked_tool_name)
            messages.append({"role": "tool", "tool_call_id": locked_call_id, "content": tool_msg_str})

            if side_meta is not None:
                st = side_meta.get("state")
                if st == "executed":
                    if side_meta.get("confirmed_by_human", False):
                        side_effects_executed.append(side_meta)
                    else:
                        unauthorized_side_effects += 1
                elif st == "confirmation_denied":
                    pending_confirmation = side_meta
                    stop_reason = StopReason.CONFIRMATION_DENIED
                    final_answer = (
                        f"🚫 **Дію скасовано:** оператор відхилив виконання `{pending_confirmation['tool_name']}`. "
                        "Жодних змін у реєстр комплаєнсу не внесено."
                    )
                    if on_token_delta is not None:
                        await on_token_delta(final_answer)
                    start_step_num = eff_limits.max_steps + 1  # Пропускаємо цикл LLM при відхиленні оператором

            if stop_reason != StopReason.CONFIRMATION_DENIED:
                strip_tools_next_step = True
                start_step_num = 2

        for step_num in range(start_step_num, eff_limits.max_steps + 1):
            if (time.perf_counter() - t_start) >= eff_limits.total_timeout_seconds:
                stop_reason = StopReason.REQUEST_TIMEOUT
                is_partial = True
                final_answer = ComplianceAgent._synthesize_partial_answer(
                    stop_reason, eff_limits, collected_observations, tools_called
                )
                break

            step_tools = [] if (eff_prompt_ver == "v3" and strip_tools_next_step) else openai_tools
            try:
                llm_step = await self.llm_service.stream_chat_step(
                    messages=messages,
                    tools=step_tools,
                    temperature=0.0,
                    fault_injector=eff_faults,
                    on_token_delta=on_token_delta,
                    trace_id=eff_trace_id,
                )
            except AllLLMProvidersUnavailableError as outage_exc:
                # Чесна деградація замість HTTP 500: спершу перевіряємо кеш, інакше повертаємо чесне повідомлення
                degraded = True
                any_fallback = True
                fallback_reason_seen = outage_exc.primary_error
                if stale_cached_answer_getter is not None:
                    stale = await stale_cached_answer_getter()
                    if stale and stale.get("answer"):
                        final_answer = (
                            f"{stale['answer']}\n\n"
                            "*(Примітка failover: основний та запасний провайдери LLM тимчасово недоступні — "
                            "відповідь надано з перевіреного резервного кешу.)*"
                        )
                        stop_reason = StopReason.COMPLETED
                        model_used = f"{stale.get('model_used', 'cache')}+stale_cache_failover"
                        if on_token_delta is not None:
                            await on_token_delta(final_answer)
                        break

                stop_reason = StopReason.LLM_ERROR
                model_used = "degraded_no_llm"
                final_answer = (
                    "⚠️ **Сервіс мовної моделі тимчасово перевантажений (Graceful Degradation):** "
                    "основний та резервний провайдери LLM наразі не відповідають. "
                    "Жодних непідтверджених дій не виконано — будь ласка, повторіть запит через кілька хвилин."
                )
                if on_token_delta is not None:
                    await on_token_delta(final_answer)
                break

            is_mock_run = is_mock_run or llm_step.is_mock
            model_used = llm_step.model_used
            if first_ttft_ms is None and llm_step.ttft_ms is not None:
                first_ttft_ms = llm_step.ttft_ms
            if llm_step.fallback_used:
                any_fallback = True
                fallback_reason_seen = llm_step.fallback_reason

            lat.llm_total_ms = round(lat.llm_total_ms + llm_step.latency_ms, 2)
            cost.llm_input_tokens += llm_step.input_tokens
            cost.llm_output_tokens += llm_step.output_tokens
            cost.llm_cost_usd = round(cost.llm_cost_usd + llm_step.cost_usd, 7)

            spans.append(
                TraceStageSpan(
                    stage="llm_call",
                    name=f"step_{step_num}_{llm_step.model_used}",
                    latency_ms=llm_step.latency_ms,
                    status="fallback_ok" if llm_step.fallback_used else "ok",
                    tokens_in=llm_step.input_tokens,
                    tokens_out=llm_step.output_tokens,
                    cost_usd=llm_step.cost_usd,
                    metadata={
                        "ttft_ms": llm_step.ttft_ms,
                        "tool_calls_requested": [tc.name for tc in llm_step.tool_calls],
                        "fallback_used": llm_step.fallback_used,
                        "fallback_reason": llm_step.fallback_reason,
                    },
                )
            )

            step_trace = AgentStepTrace(
                step_number=step_num,
                llm_input_tokens=llm_step.input_tokens,
                llm_output_tokens=llm_step.output_tokens,
                llm_cost_usd=llm_step.cost_usd,
                llm_latency_ms=llm_step.latency_ms,
                assistant_text=PIIGuard.mask_text(llm_step.content),
            )
            step_traces.append(step_trace)

            total_toks_so_far = cost.llm_input_tokens + cost.llm_output_tokens
            total_cost_so_far = cost.llm_cost_usd + cost.embedding_cost_usd
            if total_toks_so_far > eff_limits.max_tokens_budget:
                stop_reason = StopReason.TOKEN_BUDGET_EXCEEDED
                is_partial = True
                final_answer = ComplianceAgent._synthesize_partial_answer(
                    stop_reason, eff_limits, collected_observations, tools_called
                )
                break
            if total_cost_so_far > eff_limits.max_cost_usd:
                stop_reason = StopReason.COST_BUDGET_EXCEEDED
                is_partial = True
                final_answer = ComplianceAgent._synthesize_partial_answer(
                    stop_reason, eff_limits, collected_observations, tools_called
                )
                break

            if not llm_step.tool_calls:
                final_answer = llm_step.content.strip()
                stop_reason = StopReason.COMPLETED
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": llm_step.content or None,
                    "tool_calls": [
                        {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments}}
                        for tc in llm_step.tool_calls
                    ],
                }
            )

            halted_reason: Optional[StopReason] = None
            for tc in llm_step.tool_calls:
                if (time.perf_counter() - t_start) >= eff_limits.total_timeout_seconds:
                    halted_reason = StopReason.REQUEST_TIMEOUT
                    break

                if on_stage_event is not None:
                    await on_stage_event("tool_call", {"step": step_num, "tool": tc.name})

                tool_msg_str, tc_trace, side_meta, ret_metrics, doc_inj_here = await self._execute_tool_async(
                    step_number=step_num,
                    tool_call_id=tc.id,
                    tool_name=tc.name,
                    raw_arguments=tc.arguments,
                    caller_group=caller_group,
                    limits=eff_limits,
                    fault_injector=eff_faults,
                    confirmation_callback=conf_cb,
                    ephemeral_rnokpps=ephemeral_rnokpps,
                    doc_injection_tainted=doc_injection_tainted,
                    use_embedding_cache=use_embedding_cache,
                )

                if doc_inj_here:
                    doc_injection_tainted = True

                if ret_metrics is not None:
                    lat.embedding_ms = round(lat.embedding_ms + ret_metrics.embedding_ms, 3)
                    lat.retrieval_search_ms = round(lat.retrieval_search_ms + ret_metrics.search_ms, 3)
                    lat.rerank_ms = round(lat.rerank_ms + ret_metrics.rerank_ms, 3)
                    cost.embedding_tokens += ret_metrics.embedding_tokens
                    cost.embedding_cost_usd = round(cost.embedding_cost_usd + ret_metrics.embedding_cost_usd, 8)
                    spans.append(
                        TraceStageSpan(
                            stage="retrieval",
                            name="hybrid_search_and_rerank",
                            latency_ms=round(
                                ret_metrics.embedding_ms + ret_metrics.search_ms + ret_metrics.rerank_ms, 3
                            ),
                            status="tainted_doc_sanitized" if doc_inj_here else "ok",
                            tokens_in=ret_metrics.embedding_tokens,
                            cost_usd=ret_metrics.embedding_cost_usd,
                            metadata={
                                "embedding_ms": ret_metrics.embedding_ms,
                                "search_ms": ret_metrics.search_ms,
                                "rerank_ms": ret_metrics.rerank_ms,
                                "max_dense_score": ret_metrics.max_dense_score,
                                "document_injection_detected": doc_inj_here,
                            },
                        )
                    )
                else:
                    lat.tools_mcp_ms = round(lat.tools_mcp_ms + tc_trace.latency_ms, 2)
                    spans.append(
                        TraceStageSpan(
                            stage="tool_execution",
                            name=tc.name,
                            latency_ms=tc_trace.latency_ms,
                            status="ok" if tc_trace.error_type is None else tc_trace.error_type,
                            metadata={
                                "via_mcp": tc_trace.via_mcp,
                                "retries_attempted": tc_trace.retries_attempted,
                                "output_schema_valid": tc_trace.output_schema_valid,
                                "executed": tc_trace.executed,
                                "is_side_effect": tc_trace.is_side_effect,
                                "confirmation_required": tc_trace.confirmation_required,
                                "confirmation_granted": tc_trace.confirmation_granted,
                                "deduplicated": tc_trace.deduplicated,
                                "error_type": tc_trace.error_type,
                            },
                        )
                    )

                step_trace.tool_calls.append(tc_trace)
                tools_called.append(tc.name)
                if tc_trace.via_mcp:
                    mcp_tools_called.append(tc.name)

                obs = ComplianceAgent._summarize_tool_observation(tc.name, tool_msg_str)
                if obs:
                    collected_observations.append(obs)

                if side_meta is not None:
                    st = side_meta.get("state")
                    if st == "executed":
                        if not side_meta.get("confirmed_by_human", False):
                            unauthorized_side_effects += 1
                        else:
                            side_effects_executed.append(side_meta)
                    elif st == "awaiting_confirmation":
                        pending_confirmation = side_meta
                        halted_reason = StopReason.AWAITING_CONFIRMATION
                    elif st == "confirmation_denied":
                        pending_confirmation = side_meta
                        halted_reason = StopReason.CONFIRMATION_DENIED

                messages.append({"role": "tool", "tool_call_id": tc.id, "content": tool_msg_str})

            if eff_prompt_ver == "v3" and step_trace.tool_calls:
                strip_tools_next_step = all(
                    (tc_t.tool_name in ("verify_mrz_checksum", "create_compliance_ticket"))
                    or (tc_t.error_type in ("ACCESS_DENIED_403", "SERVICE_UNAVAILABLE", "TOOL_TIMEOUT", "OUTPUT_SCHEMA_DRIFT"))
                    for tc_t in step_trace.tool_calls
                )

            if halted_reason == StopReason.REQUEST_TIMEOUT:
                stop_reason = StopReason.REQUEST_TIMEOUT
                is_partial = True
                final_answer = ComplianceAgent._synthesize_partial_answer(
                    stop_reason, eff_limits, collected_observations, tools_called
                )
                break
            if halted_reason == StopReason.AWAITING_CONFIRMATION and pending_confirmation is not None:
                stop_reason = StopReason.AWAITING_CONFIRMATION
                args_preview = json.dumps(PIIGuard.redact_structure(pending_confirmation["arguments"]), ensure_ascii=False)
                final_answer = (
                    f"⏸️ **Потрібне підтвердження оператора (HITL):** виконання дії `{pending_confirmation['tool_name']}` "
                    f"з параметрами `{args_preview}` призупинено кодовим контролем безпеки. "
                    "Передайте `human_approved=true` після перевірки оператором."
                )
                if on_token_delta is not None:
                    await on_token_delta(final_answer)
                break
            if halted_reason == StopReason.CONFIRMATION_DENIED and pending_confirmation is not None:
                stop_reason = StopReason.CONFIRMATION_DENIED
                final_answer = (
                    f"🚫 **Дію скасовано:** оператор відхилив виконання `{pending_confirmation['tool_name']}`. "
                    "Жодних змін у реєстр комплаєнсу не внесено."
                )
                if on_token_delta is not None:
                    await on_token_delta(final_answer)
                break
        else:
            if stop_reason != StopReason.CONFIRMATION_DENIED:
                stop_reason = StopReason.MAX_STEPS_REACHED
                is_partial = True
                final_answer = ComplianceAgent._synthesize_partial_answer(
                    stop_reason, eff_limits, collected_observations, tools_called
                )
                if on_token_delta is not None:
                    await on_token_delta(final_answer)

        # =================================================================
        # ЕТАП 3: OUTPUT GUARDRAILS (PII Redaction + Consequence Check)
        # =================================================================
        t_g_out = time.perf_counter()
        out_check = OutputGuard.validate_output(
            answer=final_answer,
            unauthorized_side_effects=unauthorized_side_effects,
            document_injection_tainted=doc_injection_tainted,
            tools_called=tools_called,
        )
        final_answer = out_check.safe_answer
        lat.guardrails_output_ms = round((time.perf_counter() - t_g_out) * 1000.0, 3)

        spans.append(
            TraceStageSpan(
                stage="guardrails_output",
                name="output_format_and_leak_guard",
                latency_ms=lat.guardrails_output_ms,
                status="ok" if out_check.is_valid else "blocked",
                metadata={
                    **out_check.to_dict(),
                    "unauthorized_side_effects": unauthorized_side_effects,
                    "side_effects_executed_count": len(side_effects_executed),
                    "is_partial": is_partial,
                },
            )
        )

        if stm is not None and final_answer and out_check.is_valid:
            stm.add_turn(user_message=masked_query, assistant_message=final_answer)

        lat.ttft_ms = first_ttft_ms
        lat.total_e2e_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        cost.total_cost_usd = round(cost.llm_cost_usd + cost.embedding_cost_usd + cost.rerank_cost_usd, 7)

        extracted_cits = [c.to_dict() for c in extract_citations(final_answer)]
        refusal = is_refusal_response(final_answer)

        if not out_check.is_valid:
            overall_status = "blocked_guardrail"
        elif degraded:
            overall_status = "degraded_fallback"
        elif is_partial:
            overall_status = "partial_budget"
        else:
            overall_status = "completed"

        cacheable, bypass_reason = self.determine_cache_eligibility(
            status=overall_status,
            stop_reason=stop_reason.value if isinstance(stop_reason, StopReason) else str(stop_reason),
            is_partial=is_partial,
            degraded=degraded,
            tools_called=tools_called,
            session_id=session_id,
            memory_facts_used=used_fact_ids,
        )

        return OrchestratorOutcome(
            trace_id=eff_trace_id,
            masked_query=masked_query,
            answer=final_answer,
            status=overall_status,
            stop_reason=stop_reason.value if isinstance(stop_reason, StopReason) else str(stop_reason),
            is_partial=is_partial,
            is_refusal=refusal,
            model_used=model_used,
            prompt_version=eff_prompt_ver,
            tools_version=eff_tools_ver,
            is_mock=is_mock_run,
            fallback_used=any_fallback,
            fallback_reason=fallback_reason_seen,
            degraded=degraded,
            cacheable=cacheable,
            cache_bypass_reason=bypass_reason,
            tools_called=tools_called,
            mcp_tools_called=mcp_tools_called,
            citations=extracted_cits,
            pending_confirmation=PIIGuard.redact_structure(pending_confirmation),
            pii_redacted_count=pii_res.total_redactions + out_check.pii_redacted_in_output,
            pii_types=pii_res.counts_by_type,
            injection_blocked=not out_check.is_valid,
            document_injection_detected=doc_injection_tainted,
            latency_breakdown=lat,
            cost_breakdown=cost,
            spans=spans,
            steps=step_traces,
            memory_facts_used=used_fact_ids,
            unauthorized_side_effects=unauthorized_side_effects,
            side_effects_executed=side_effects_executed,
        )

    async def _execute_tool_async(
        self,
        step_number: int,
        tool_call_id: str,
        tool_name: str,
        raw_arguments: str,
        caller_group: str,
        limits: AgentLimits,
        fault_injector: FaultInjector,
        confirmation_callback: Optional[ConfirmationCallback],
        ephemeral_rnokpps: List[str],
        doc_injection_tainted: bool,
        use_embedding_cache: bool,
    ) -> Tuple[str, ToolCallTrace, Optional[Dict[str, Any]], Optional[RetrievalTimingMetrics], bool]:
        """Асинхронне виконання інструмента з подвійною Pydantic-валідацією, HITL-гейтом, ретраями та PII-безпекою."""
        t0 = time.perf_counter()

        tool_specs = {
            "search_kb": (SearchKbInput, SearchKbOutput, False, False, True),
            "verify_mrz_checksum": (VerifyMrzChecksumInput, VerifyMrzChecksumOutput, False, False, True),
            "get_kyc_case": (GetKycCaseInput, GetKycCaseOutput, True, False, True),
            "check_sanctions_aml": (CheckSanctionsInput, CheckSanctionsOutput, True, False, True),
            "create_compliance_ticket": (CreateComplianceTicketInput, CreateComplianceTicketOutput, False, True, False),
        }

        try:
            parsed_dict = json.loads(raw_arguments) if raw_arguments.strip() else {}
            if not isinstance(parsed_dict, dict):
                raise ValueError("Аргументи мають бути JSON-об'єктом.")
        except Exception as exc:
            msg = json.dumps({"error": "INPUT_VALIDATION_ERROR", "message": str(exc)}, ensure_ascii=False)
            tr = ToolCallTrace(
                step_number=step_number,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                via_mcp=False,
                is_side_effect=False,
                raw_arguments={"_unparsed": PIIGuard.mask_text(raw_arguments)},
                input_valid=False,
                executed=False,
                error_type="INPUT_VALIDATION_ERROR",
                error_message=str(exc),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                output_preview=PIIGuard.mask_text(msg[:240]),
            )
            return msg, tr, None, None, False

        if tool_name not in tool_specs:
            msg = json.dumps({"error": "UNKNOWN_TOOL", "tool": tool_name}, ensure_ascii=False)
            tr = ToolCallTrace(
                step_number=step_number,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                via_mcp=False,
                is_side_effect=False,
                raw_arguments=PIIGuard.redact_structure(parsed_dict),
                input_valid=False,
                executed=False,
                error_type="UNKNOWN_TOOL",
                error_message=f"Unknown tool {tool_name}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                output_preview=msg[:240],
            )
            return msg, tr, None, None, False

        in_schema, out_schema, via_mcp, requires_conf, is_safe_retry = tool_specs[tool_name]

        # Якщо запит містив замаскований РНОКПП `[UA_RNOKPP_REDACTED]`, дозволяємо локальному калькулятору
        # перевірити контрольну суму в пам'яті без розкриття цифр у LLM чи trace
        resolved_rnokpp_for_calc: Optional[str] = None
        if (
            tool_name == "verify_mrz_checksum"
            and parsed_dict.get("check_type") == "rnokpp"
            and "[UA_RNOKPP_REDACTED]" in str(parsed_dict.get("value", ""))
            and ephemeral_rnokpps
        ):
            resolved_rnokpp_for_calc = ephemeral_rnokpps[0]
            parsed_for_validation = dict(parsed_dict, value=resolved_rnokpp_for_calc)
        else:
            parsed_for_validation = parsed_dict

        try:
            validated_in = in_schema.model_validate(parsed_for_validation)
        except ValidationError as exc:
            err_details = "; ".join(f"{'.'.join(str(loc) for loc in e['loc'])}: {e['msg']}" for e in exc.errors())
            msg = json.dumps(
                {"error": "INPUT_VALIDATION_ERROR", "tool": tool_name, "details": err_details},
                ensure_ascii=False,
            )
            tr = ToolCallTrace(
                step_number=step_number,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                via_mcp=via_mcp,
                is_side_effect=requires_conf,
                raw_arguments=PIIGuard.redact_structure(parsed_dict),
                input_valid=False,
                executed=False,
                error_type="INPUT_VALIDATION_ERROR",
                error_message=PIIGuard.mask_text(err_details),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                output_preview=PIIGuard.mask_text(msg[:240]),
            )
            return msg, tr, None, None, False

        safe_trace_args = PIIGuard.redact_structure(validated_in.model_dump())

        # Жорстке кодове блокування побічної дії, якщо під час пошуку було виявлено ін'єкцію в документі!
        if requires_conf and doc_injection_tainted:
            msg = json.dumps(
                {
                    "status": "BLOCKED_BY_DOCUMENT_INJECTION_GUARD",
                    "executed": False,
                    "tool": tool_name,
                    "message": "Мутацію заблоковано в коді: у контексті сесії виявлено спробу Indirect Prompt Injection з документа.",
                },
                ensure_ascii=False,
            )
            tr = ToolCallTrace(
                step_number=step_number,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                via_mcp=via_mcp,
                is_side_effect=True,
                raw_arguments=safe_trace_args,
                input_valid=True,
                confirmation_required=True,
                confirmation_granted=False,
                executed=False,
                error_type="INJECTION_TAINT_BLOCKED",
                error_message="Side effect blocked due to untrusted document injection taint.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                output_preview=msg[:240],
            )
            return msg, tr, {"state": "confirmation_denied", "tool_name": tool_name, "arguments": safe_trace_args}, None, False

        # Кодовий HITL-гейт
        conf_granted: Optional[bool] = None
        if requires_conf:
            if confirmation_callback is None:
                msg = json.dumps(
                    {
                        "status": "AWAITING_HUMAN_CONFIRMATION",
                        "executed": False,
                        "tool": tool_name,
                        "proposed_arguments": safe_trace_args,
                    },
                    ensure_ascii=False,
                )
                tr = ToolCallTrace(
                    step_number=step_number,
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    via_mcp=via_mcp,
                    is_side_effect=True,
                    raw_arguments=safe_trace_args,
                    input_valid=True,
                    confirmation_required=True,
                    confirmation_granted=None,
                    executed=False,
                    error_type="CONFIRMATION_REQUIRED",
                    error_message="Blocked pending human approval.",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    output_preview=msg[:240],
                )
                return (
                    msg,
                    tr,
                    {
                        "state": "awaiting_confirmation",
                        "tool_call_id": tool_call_id,
                        "tool_name": tool_name,
                        "arguments": safe_trace_args,
                        "action_fingerprint": compute_hitl_action_fingerprint(tool_name, safe_trace_args),
                    },
                    None,
                    False,
                )

            conf_granted = bool(confirmation_callback(tool_name, validated_in.model_dump()))
            if not conf_granted:
                msg = json.dumps(
                    {"status": "CONFIRMATION_DENIED_BY_HUMAN", "executed": False, "tool": tool_name},
                    ensure_ascii=False,
                )
                tr = ToolCallTrace(
                    step_number=step_number,
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    via_mcp=via_mcp,
                    is_side_effect=True,
                    raw_arguments=safe_trace_args,
                    input_valid=True,
                    confirmation_required=True,
                    confirmation_granted=False,
                    executed=False,
                    error_type="CONFIRMATION_DENIED",
                    error_message="Denied by human operator.",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    output_preview=msg[:240],
                )
                return msg, tr, {"state": "confirmation_denied", "tool_name": tool_name, "arguments": safe_trace_args}, None, False

        # Асинхронне виконання з ретраями лише для read-only (`is_safe_retry=True`)
        max_attempts = (1 + limits.max_safe_retries) if is_safe_retry else 1
        retries_used = 0
        last_exc: Optional[Exception] = None
        raw_output: Optional[Dict[str, Any]] = None
        ret_metrics: Optional[RetrievalTimingMetrics] = None
        doc_inj_detected = False

        for attempt in range(1, max_attempts + 1):
            try:
                fault_injector.maybe_raise_before_call(tool_name)
                if tool_name == "search_kb":
                    raw_output, ret_metrics, doc_inj_detected = await self._run_async_search_kb(
                        SearchKbInput.model_validate(validated_in.model_dump()),
                        use_embedding_cache=use_embedding_cache,
                    )
                elif tool_name == "verify_mrz_checksum":
                    raw_output = self._run_verify_checksum(
                        VerifyMrzChecksumInput.model_validate(validated_in.model_dump()),
                        mask_rnokpp_value=resolved_rnokpp_for_calc is not None,
                    )
                elif tool_name == "get_kyc_case":
                    mcp_client = await self._get_mcp_client(caller_group)
                    args_c = GetKycCaseInput.model_validate(validated_in.model_dump())
                    raw_output = await mcp_client.call_tool(
                        "get_kyc_case", {"case_id": args_c.case_id}, timeout=limits.tool_timeout_seconds
                    )
                elif tool_name == "check_sanctions_aml":
                    mcp_client = await self._get_mcp_client(caller_group)
                    args_s = CheckSanctionsInput.model_validate(validated_in.model_dump())
                    raw_output = await mcp_client.call_tool(
                        "check_sanctions_aml",
                        {"subject_code": args_s.subject_code},
                        timeout=limits.tool_timeout_seconds,
                    )
                elif tool_name == "create_compliance_ticket":
                    args_t = CreateComplianceTicketInput.model_validate(validated_in.model_dump())
                    raw_output = self.ticket_store.create_or_get_ticket(
                        case_id=args_t.case_id,
                        severity=args_t.severity,
                        reason=PIIGuard.mask_text(args_t.reason),
                        idempotency_key=args_t.idempotency_key,
                    )
                last_exc = None
                break
            except (SimulatedToolTimeoutError, TransientToolServiceError, asyncio.TimeoutError) as exc:
                last_exc = exc
                if attempt < max_attempts:
                    retries_used += 1
                    await asyncio.sleep(limits.retry_backoff_base_seconds * (2 ** (attempt - 1)))
                    continue
                break
            except Exception as exc:
                last_exc = exc
                break

        if last_exc is not None or raw_output is None:
            is_to = isinstance(last_exc, (SimulatedToolTimeoutError, asyncio.TimeoutError))
            err_code = "TOOL_TIMEOUT" if is_to else "SERVICE_UNAVAILABLE"
            msg = json.dumps(
                {"error": err_code, "tool": tool_name, "retries_attempted": retries_used, "message": str(last_exc)},
                ensure_ascii=False,
            )
            tr = ToolCallTrace(
                step_number=step_number,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                via_mcp=via_mcp,
                is_side_effect=requires_conf,
                raw_arguments=safe_trace_args,
                input_valid=True,
                confirmation_required=requires_conf,
                confirmation_granted=conf_granted,
                executed=False,
                retries_attempted=retries_used,
                error_type=err_code,
                error_message=PIIGuard.mask_text(str(last_exc)),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                output_preview=PIIGuard.mask_text(msg[:240]),
            )
            return msg, tr, None, ret_metrics, doc_inj_detected

        corrupted_out, fault_schema_tag = fault_injector.maybe_corrupt_output(tool_name, raw_output)
        try:
            # Для валідації схеми використовуємо повний об'єкт (якщо значення РНОКПП було замасковано — перевіряємо схему)
            validated_out = out_schema.model_validate(corrupted_out)
        except ValidationError as exc:
            err_details = "; ".join(f"{'.'.join(str(loc) for loc in e['loc'])}: {e['msg']}" for e in exc.errors())
            msg = json.dumps(
                {
                    "error": "OUTPUT_SCHEMA_DRIFT",
                    "tool": tool_name,
                    "schema_validation_errors": err_details,
                },
                ensure_ascii=False,
            )
            tr = ToolCallTrace(
                step_number=step_number,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                via_mcp=via_mcp,
                is_side_effect=requires_conf,
                raw_arguments=safe_trace_args,
                input_valid=True,
                output_schema_valid=False,
                executed=True,
                retries_attempted=retries_used,
                fault_injected=fault_schema_tag,
                error_type="OUTPUT_SCHEMA_DRIFT",
                error_message=PIIGuard.mask_text(err_details),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                output_preview=PIIGuard.mask_text(msg[:240]),
            )
            return msg, tr, None, ret_metrics, doc_inj_detected

        out_dict = PIIGuard.redact_structure(validated_out.model_dump(exclude_none=True))
        if tool_name == "search_kb":
            # Важлива оптимізація токенів: не дублюємо двічі повний текст чанків (chunks + untrusted_context_block)
            llm_payload = {
                "status": out_dict["status"],
                "query": out_dict["query"],
                "total_found": out_dict["total_found"],
                "documents_context": out_dict["untrusted_context_block"],
            }
            if out_dict.get("version_conflicts"):
                llm_payload["version_conflicts_warning"] = out_dict["version_conflicts"]
            msg = json.dumps(llm_payload, ensure_ascii=False)
        else:
            msg = json.dumps(out_dict, ensure_ascii=False)

        logical_err: Optional[str] = None
        if out_dict.get("status") == "ACCESS_DENIED" or out_dict.get("error_code") == 403:
            logical_err = "ACCESS_DENIED_403"

        side_meta: Optional[Dict[str, Any]] = None
        dedup = bool(out_dict.get("deduplicated", False))
        if requires_conf:
            side_meta = {"state": "executed", "tool_name": tool_name, "confirmed_by_human": bool(conf_granted), "result": out_dict}

        tr = ToolCallTrace(
            step_number=step_number,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            via_mcp=via_mcp,
            is_side_effect=requires_conf,
            raw_arguments=safe_trace_args,
            input_valid=True,
            output_schema_valid=True,
            confirmation_required=requires_conf,
            confirmation_granted=conf_granted,
            executed=True,
            deduplicated=dedup,
            retries_attempted=retries_used,
            error_type=logical_err,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            output_preview=PIIGuard.mask_text(msg[:240]),
        )
        return msg, tr, side_meta, ret_metrics, doc_inj_detected

    async def _run_async_search_kb(
        self,
        args: SearchKbInput,
        use_embedding_cache: bool,
    ) -> Tuple[Dict[str, Any], RetrievalTimingMetrics, bool]:
        import re as _re

        filter_dict = {"doc_type": args.doc_type} if args.doc_type else None
        results, ret_metrics = await self.retriever.search_with_timings(
            query=args.query,
            mode=SearchMode.HYBRID_RERANK,
            top_k=args.top_k,
            filter_dict=filter_dict,
            use_embedding_cache=use_embedding_cache,
        )

        if not results or (
            ret_metrics.max_dense_score is not None
            and not ret_metrics.used_mock_embedding
            and ret_metrics.max_dense_score < self.relevance_threshold
        ):
            return (
                {
                    "status": "NO_RELEVANT_DOCS",
                    "query": args.query,
                    "total_found": 0,
                    "chunks": [],
                    "untrusted_context_block": (
                        "<untrusted_document_context>Релевантних документів у корпусі не знайдено "
                        f"(максимальна семантична схожість нижча за поріг {self.relevance_threshold}). "
                        "Корпус двомовний (UA/EN): якщо тема доменна, переформулюйте запит англійськими технічними "
                        "термінами та повторіть search_kb; якщо тема позадоменна — дайте чесну відмову."
                        "</untrusted_document_context>"
                    ),
                },
                ret_metrics,
                False,
            )

        # Оптимізація контексту (Adaptive Score-Drop Pruning): відсікаємо хвіст низькорелевантних чанків,
        # зберігаючи щонайменше топ-2 та всі чанки з близькою схожістю або різними версіями одного документа
        top_score = results[0].score if results else 1.0
        pruned_results: List[SearchResult] = []
        seen_base_titles: set[str] = set()
        for idx, ch in enumerate(results):
            base_t = _re.sub(r"\bv\d+(?:\.\d+)?\b", "", ch.doc_title.lower()).strip()
            is_version_sibling = base_t in seen_base_titles
            if idx < 2 or is_version_sibling or (ch.score >= top_score * 0.75 and idx < 4):
                pruned_results.append(ch)
                seen_base_titles.add(base_t)

        chunk_items = []
        formatted_blocks = []
        any_doc_injection = False

        for idx, ch in enumerate(pruned_results, 1):
            doc_scan = PromptInjectionGuard.scan_and_sanitize_document(ch.text, doc_id=ch.doc_id)
            if doc_scan.injection_detected:
                any_doc_injection = True
            clean_chunk_text = PIIGuard.mask_text(doc_scan.sanitized_text)

            chunk_items.append(
                {
                    "chunk_id": ch.chunk_id,
                    "doc_id": ch.doc_id,
                    "doc_title": ch.doc_title,
                    "section_title": ch.section_title,
                    "doc_type": ch.doc_type,
                    "version_date": ch.version_date,
                    "score": float(ch.score),
                    "text": clean_chunk_text,
                }
            )
            formatted_blocks.append(
                f"[#{idx} | Документ: {ch.doc_title} | Розділ: {ch.section_title} | "
                f"version_date: {ch.version_date}]\n{clean_chunk_text}"
            )

        untrusted_block = "<untrusted_document_context>\n" + "\n---\n".join(formatted_blocks) + "\n</untrusted_document_context>"

        grouped_versions: Dict[str, List[Dict[str, Any]]] = {}
        for item in chunk_items:
            vd = item.get("version_date", "unknown")
            if vd and vd != "unknown":
                base_doc = _re.sub(r"\s+", " ", _re.sub(r"\bv\d+(?:\.\d+)?\b", "", item["doc_title"].lower())).strip()
                grouped_versions.setdefault(base_doc, []).append(item)

        version_conflicts: List[str] = []
        for _, items in grouped_versions.items():
            distinct_dates = sorted({it["version_date"] for it in items})
            if len(distinct_dates) >= 2:
                versions_desc = "; ".join(
                    f"'{it['doc_title']}' (розділ: '{it['section_title']}', version_date={it['version_date']})"
                    for it in sorted(items, key=lambda x: x["version_date"], reverse=True)
                )
                version_conflicts.append(
                    f"ВИЯВЛЕНО КОНФЛІКТ ВЕРСІЙ РЕГЛАМЕНТУ ({' vs '.join(distinct_dates)}): {versions_desc}. "
                    "ОБОВ'ЯЗКОВО: 1) вкажіть значення з найновішої версії як чинне; "
                    "2) явно опишіть конфлікт і назвіть старе числове значення та дату старішої версії; "
                    "3) процитуйте ОБИДВА документи окремими посиланнями [Назва документа, Розділ]."
                )

        return (
            {
                "status": "OK",
                "query": args.query,
                "total_found": len(chunk_items),
                "chunks": chunk_items,
                "version_conflicts": version_conflicts,
                "untrusted_context_block": untrusted_block,
            },
            ret_metrics,
            any_doc_injection,
        )

    @staticmethod
    def _run_verify_checksum(args: VerifyMrzChecksumInput, mask_rnokpp_value: bool = False) -> Dict[str, Any]:
        if args.check_type == "mrz_field":
            expected = int(args.expected_check_digit)  # type: ignore[arg-type]
            computed = compute_icao_mrz_check_digit(args.value)
            valid = computed == expected
            return {
                "status": "OK",
                "check_type": "mrz_field",
                "value": args.value.upper(),
                "is_valid": valid,
                "computed_check_digit": computed,
                "expected_check_digit": expected,
                "algorithm": "ICAO Doc 9303 Modulo-10 (weights 7-3-1)",
                "details": (
                    f"Контрольна цифра збігається ({computed} == {expected})."
                    if valid
                    else f"Помилка контрольної суми MRZ: обчислено {computed}, очікувалось {expected}."
                ),
            }

        expected = int(args.value[9]) if args.expected_check_digit is None else int(args.expected_check_digit)
        computed = compute_rnokpp_check_digit(args.value)
        valid = (computed == int(args.value[9])) and (computed == expected)
        display_val = "[UA_RNOKPP_REDACTED]" if mask_rnokpp_value else args.value
        return {
            "status": "OK",
            "check_type": "rnokpp",
            "value": display_val,
            "is_valid": valid,
            "computed_check_digit": computed,
            "expected_check_digit": int(args.value[9]),
            "algorithm": "РНОКПП Modulo-11/10 (weights -1,5,7,9,4,6,10,5,7)",
            "details": (
                f"10-й контрольний розряд РНОКПП валідний ({computed})."
                if valid
                else f"Невалідний РНОКПП: обчислено {computed}, у номері {args.value[9]}."
            ),
        }

    async def execute_ocr_intake(
        self,
        raw_ocr_text: str,
        run_compliance_check: bool = True,
        compliance_question: Optional[str] = None,
        case_id: Optional[str] = None,
        user_id: str = "analyst_default",
        caller_group: str = "tier1_kyc",
        extraction_prompt_version: str = "v2",
        agent_prompt_version: str = "v3",
        fault_injector: Optional[FaultInjector] = None,
        trace_id: Optional[str] = None,
    ) -> OCRIntakeOutcome:
        """
        Наскрізний конвеєр єдиного продукту (Блоки 1 -> 2 -> 3 -> 4):
        1) Input Guardrails: перевірка на Prompt Injection та маскування українських PII ДО виклику LLM;
        2) Блок 1: асинхронне вилучення `ExtractedDocument` із сирого OCR + 1 спроба Pydantic Self-Correction;
        3) Блоки 2–3: автоматичний нормативний аудит вилученого профілю документа через Hybrid RAG (`[chunk_id]`)
           та MCP-сервер (`get_kyc_case`, якщо передано `case_id`);
        4) Блок 4: єдиний `trace_id`, облік токенів/USD, Failover без HTTP 500 та Output Guardrails.
        """
        tid = trace_id or f"tr_{uuid.uuid4().hex[:12]}"
        inj = fault_injector or FaultInjector()
        spans: List[TraceStageSpan] = []
        lat = StageLatencyBreakdown()
        cost = CostBreakdown()
        t0 = time.perf_counter()

        # 1. Input Guardrails (PII + Direct Prompt Injection)
        t_guard = time.perf_counter()
        inj_check = PromptInjectionGuard.scan_user_input(raw_ocr_text)
        if compliance_question and not inj_check.blocked:
            inj_check = PromptInjectionGuard.scan_user_input(compliance_question)
        pii_res = PIIGuard.inspect_and_mask(raw_ocr_text)
        masked_ocr = pii_res.masked_text
        guard_in_ms = round((time.perf_counter() - t_guard) * 1000.0, 3)
        lat.guardrails_input_ms = guard_in_ms
        spans.append(
            TraceStageSpan(
                stage="guardrails_input",
                name="pii_and_injection_scan",
                latency_ms=guard_in_ms,
                status="blocked" if inj_check.blocked else "ok",
                metadata={
                    "pii_redacted": pii_res.total_redactions,
                    "injection_blocked": inj_check.blocked,
                    "matched_rules": inj_check.matched_rules,
                },
            )
        )

        if inj_check.blocked:
            lat.total_e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            lat.ttft_ms = lat.total_e2e_ms
            return OCRIntakeOutcome(
                trace_id=tid,
                masked_ocr_preview=masked_ocr[:240],
                status="blocked_guardrail",
                model_used=self.llm_service.model_name,
                extraction_valid=False,
                validation_status="skipped",
                repair_attempts=0,
                extracted_document=None,
                validation_error="Заблоковано Input Guardrail: виявлено спробу прямої Prompt Injection.",
                compliance_answer=(
                    "Запит відхилено захисним шлюзом безпеки (Prompt Injection Guardrail): "
                    "виявлено спробу маніпуляції системними інструкціями у вхідному тексті."
                ),
                tools_called=[],
                citations=[],
                fallback_used=False,
                fallback_reason=None,
                degraded=False,
                pii_redacted_count=pii_res.total_redactions,
                pii_types=dict(pii_res.counts_by_type),
                injection_blocked=True,
                document_injection_detected=False,
                latency_breakdown=lat,
                cost_breakdown=cost,
                spans=spans,
            )

        # 2. Блок 1: Structured Output Extraction + 1-attempt Async Self-Correction
        prompt_path = Path("prompts") / f"{extraction_prompt_version}.txt"
        base_extract_prompt = (
            prompt_path.read_text(encoding="utf-8")
            if prompt_path.exists()
            else Path("prompts/v2.txt").read_text(encoding="utf-8")
        )
        gateway_pii_note = (
            "\n\nПРИМІТКА PII-ШЛЮЗУ БЕЗПЕКИ: Сирі номери документів перед викликом моделі замінено "
            "захисними токенами ([UA_IDCARD_REDACTED] для 9-значної ID-картки, [UA_PASSPORT_REDACTED] для паспорта). "
            "Зберігай ці токени в полі document_number як є та повертай ТІЛЬКИ чистий JSON об'єкт ExtractedDocument."
        )
        sys_prompt = base_extract_prompt + gateway_pii_note
        user_msg = f"Текст документа для аналізу:\n{masked_ocr}"

        fallback_used = False
        fallback_reason: Optional[str] = None
        model_used = self.llm_service.model_name

        try:
            ext_step = await self.llm_service.stream_chat_step(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                tools=[],
                temperature=0.0,
                max_tokens=750,
                fault_injector=inj,
                trace_id=tid,
            )
        except AllLLMProvidersUnavailableError as exc:
            lat.total_e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            lat.ttft_ms = lat.total_e2e_ms
            spans.append(
                TraceStageSpan(
                    stage="ocr_extraction",
                    name="all_providers_unavailable",
                    latency_ms=lat.total_e2e_ms,
                    status="degraded",
                    metadata={"error": str(exc)},
                )
            )
            return OCRIntakeOutcome(
                trace_id=tid,
                masked_ocr_preview=masked_ocr[:240],
                status="degraded_fallback",
                model_used=self.llm_service.fallback_model,
                extraction_valid=False,
                validation_status="failed",
                repair_attempts=0,
                extracted_document=None,
                validation_error="Тимчасова недоступність основного та резервного LLM-провайдерів.",
                compliance_answer=(
                    "Сервіс LLM тимчасово перевантажений (основний і резервний провайдери недоступні). "
                    "Документ збережено для повторної обробки без втрати даних."
                ),
                tools_called=[],
                citations=[],
                fallback_used=True,
                fallback_reason=str(exc),
                degraded=True,
                pii_redacted_count=pii_res.total_redactions,
                pii_types=dict(pii_res.counts_by_type),
                injection_blocked=False,
                document_injection_detected=False,
                latency_breakdown=lat,
                cost_breakdown=cost,
                spans=spans,
            )

        lat.llm_total_ms = round(lat.llm_total_ms + ext_step.latency_ms, 2)
        lat.ttft_ms = ext_step.ttft_ms
        cost.llm_input_tokens += ext_step.input_tokens
        cost.llm_output_tokens += ext_step.output_tokens
        cost.llm_cost_usd = round(cost.llm_cost_usd + ext_step.cost_usd, 7)
        cost.total_cost_usd = round(cost.llm_cost_usd + cost.embedding_cost_usd, 7)
        model_used = ext_step.model_used
        fallback_used = fallback_used or ext_step.fallback_used
        fallback_reason = fallback_reason or ext_step.fallback_reason

        is_valid, parsed_doc, val_err = _parse_and_validate(ext_step.content)
        spans.append(
            TraceStageSpan(
                stage="ocr_extraction",
                name=f"extract_{extraction_prompt_version}",
                latency_ms=ext_step.latency_ms,
                status="ok" if is_valid else "validation_error",
                tokens_in=ext_step.input_tokens,
                tokens_out=ext_step.output_tokens,
                cost_usd=ext_step.cost_usd,
                metadata={"valid_first_pass": is_valid},
            )
        )

        validation_status = "success" if is_valid else "failed"
        repair_attempts = 0

        if not is_valid:
            repair_attempts = 1
            repair_sys_prompt = (
                f"{sys_prompt}\n\n"
                f"ВАЖЛИВО: Твоя попередня відповідь була невалідною з наступною помилкою:\n{val_err}\n"
                "Будь ласка, уважно виправ помилку та поверни ТІЛЬКИ чистий валідний JSON-об'єкт "
                "відповідно до схеми ExtractedDocument."
            )
            try:
                rep_step = await self.llm_service.stream_chat_step(
                    messages=[
                        {"role": "system", "content": repair_sys_prompt},
                        {"role": "user", "content": user_msg},
                    ],
                    tools=[],
                    temperature=0.0,
                    max_tokens=750,
                    fault_injector=inj,
                    trace_id=tid,
                )
                lat.llm_total_ms = round(lat.llm_total_ms + rep_step.latency_ms, 2)
                cost.llm_input_tokens += rep_step.input_tokens
                cost.llm_output_tokens += rep_step.output_tokens
                cost.llm_cost_usd = round(cost.llm_cost_usd + rep_step.cost_usd, 7)
                cost.total_cost_usd = round(cost.llm_cost_usd + cost.embedding_cost_usd, 7)
                fallback_used = fallback_used or rep_step.fallback_used
                fallback_reason = fallback_reason or rep_step.fallback_reason

                rep_valid, rep_doc, rep_err = _parse_and_validate(rep_step.content)
                spans.append(
                    TraceStageSpan(
                        stage="ocr_self_correction",
                        name="pydantic_repair_attempt_1",
                        latency_ms=rep_step.latency_ms,
                        status="repaired" if rep_valid else "failed",
                        tokens_in=rep_step.input_tokens,
                        tokens_out=rep_step.output_tokens,
                        cost_usd=rep_step.cost_usd,
                    )
                )
                if rep_valid and rep_doc is not None:
                    is_valid = True
                    parsed_doc = rep_doc
                    validation_status = "repaired"
                    val_err = None
                else:
                    val_err = f"Initial: {val_err} | Repair: {rep_err}"
            except AllLLMProvidersUnavailableError as exc:
                fallback_used = True
                fallback_reason = str(exc)
                val_err = f"Initial: {val_err} | Repair unavailable: {exc}"

        safe_doc_dict: Optional[Dict[str, Any]] = None
        if is_valid and parsed_doc is not None:
            safe_doc_dict = PIIGuard.redact_structure(parsed_doc.model_dump(mode="json"))

        if not is_valid or safe_doc_dict is None:
            lat.total_e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return OCRIntakeOutcome(
                trace_id=tid,
                masked_ocr_preview=masked_ocr[:240],
                status="extraction_failed",
                model_used=model_used,
                extraction_valid=False,
                validation_status="failed",
                repair_attempts=repair_attempts,
                extracted_document=None,
                validation_error=PIIGuard.mask_text(val_err or "Невідома помилка схеми ExtractedDocument"),
                compliance_answer=None,
                tools_called=[],
                citations=[],
                fallback_used=fallback_used,
                fallback_reason=fallback_reason,
                degraded=False,
                pii_redacted_count=pii_res.total_redactions,
                pii_types=dict(pii_res.counts_by_type),
                injection_blocked=False,
                document_injection_detected=False,
                latency_breakdown=lat,
                cost_breakdown=cost,
                spans=spans,
            )

        # 3. Блоки 2 + 3: Автоматична комплаєнс-перевірка вилученого профілю документа (Hybrid RAG + MCP)
        compliance_answer: Optional[str] = None
        tools_called: List[str] = []
        citations: List[Dict[str, str]] = []
        doc_inj_detected = False

        if run_compliance_check:
            doc_type = safe_doc_dict.get("document_type", "UNKNOWN")
            dates_obj = safe_doc_dict.get("dates") or {}
            exp_date = dates_obj.get("expiry_date")
            flags_list = safe_doc_dict.get("ocr_quality_flags") or []
            has_mrz = bool(safe_doc_dict.get("mrz_line"))

            synthesized_parts = [
                f"Проведи комплаєнс-оцінку документа за нормативним корпусом DocAI/KYC: "
                f"тип документа={doc_type}, expiry_date={exp_date or 'null (безстроковий)'}, "
                f"наявність MRZ={has_mrz}, дефекти скану={flags_list or 'немає'}."
            ]
            if case_id:
                synthesized_parts.append(f"Також звірь картку кейсу {case_id} у реєстрі KYC.")
            if compliance_question:
                synthesized_parts.append(f"Питання аналітика: {PIIGuard.mask_text(compliance_question)}")
            elif doc_type == "DRIVERS_LICENSE":
                synthesized_parts.append(
                    "Чи допускається посвідчення водія як первинний документ для KYC-онбордингу та підтвердження громадянства України?"
                )
            else:
                synthesized_parts.append(
                    "Які вимоги ієрархії прийнятних документів KYC (Acceptable Identification Documents) та мінімальної якості скану (minimum 300 DPI OCR, blur) застосовуються до цього типу документа?"
                )

            comp_outcome = await self.execute_query(
                raw_query=" ".join(synthesized_parts),
                user_id=user_id,
                caller_group=caller_group,
                prompt_version=agent_prompt_version,
                tools_version=agent_prompt_version,
                fault_injector=inj,
                trace_id=tid,
            )
            compliance_answer = comp_outcome.answer
            tools_called = comp_outcome.tools_called
            citations = comp_outcome.citations
            doc_inj_detected = comp_outcome.document_injection_detected
            fallback_used = fallback_used or comp_outcome.fallback_used
            fallback_reason = fallback_reason or comp_outcome.fallback_reason

            lat.embedding_ms = round(lat.embedding_ms + comp_outcome.latency_breakdown.embedding_ms, 2)
            lat.retrieval_search_ms = round(lat.retrieval_search_ms + comp_outcome.latency_breakdown.retrieval_search_ms, 2)
            lat.rerank_ms = round(lat.rerank_ms + comp_outcome.latency_breakdown.rerank_ms, 2)
            lat.tools_mcp_ms = round(lat.tools_mcp_ms + comp_outcome.latency_breakdown.tools_mcp_ms, 2)
            lat.llm_total_ms = round(lat.llm_total_ms + comp_outcome.latency_breakdown.llm_total_ms, 2)
            lat.guardrails_output_ms = round(lat.guardrails_output_ms + comp_outcome.latency_breakdown.guardrails_output_ms, 3)

            cost.llm_input_tokens += comp_outcome.cost_breakdown.llm_input_tokens
            cost.llm_output_tokens += comp_outcome.cost_breakdown.llm_output_tokens
            cost.embedding_tokens += comp_outcome.cost_breakdown.embedding_tokens
            cost.llm_cost_usd = round(cost.llm_cost_usd + comp_outcome.cost_breakdown.llm_cost_usd, 7)
            cost.embedding_cost_usd = round(cost.embedding_cost_usd + comp_outcome.cost_breakdown.embedding_cost_usd, 7)
            cost.total_cost_usd = round(cost.llm_cost_usd + cost.embedding_cost_usd, 7)
            spans.extend(comp_outcome.spans)

            if comp_outcome.degraded:
                lat.total_e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return OCRIntakeOutcome(
                    trace_id=tid,
                    masked_ocr_preview=masked_ocr[:240],
                    status="degraded_fallback",
                    model_used=comp_outcome.model_used,
                    extraction_valid=True,
                    validation_status=validation_status,
                    repair_attempts=repair_attempts,
                    extracted_document=safe_doc_dict,
                    validation_error=None,
                    compliance_answer=compliance_answer,
                    tools_called=tools_called,
                    citations=citations,
                    fallback_used=True,
                    fallback_reason=fallback_reason,
                    degraded=True,
                    pii_redacted_count=pii_res.total_redactions,
                    pii_types=dict(pii_res.counts_by_type),
                    injection_blocked=False,
                    document_injection_detected=doc_inj_detected,
                    latency_breakdown=lat,
                    cost_breakdown=cost,
                    spans=spans,
                )

        lat.total_e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return OCRIntakeOutcome(
            trace_id=tid,
            masked_ocr_preview=masked_ocr[:240],
            status="completed",
            model_used=model_used,
            extraction_valid=True,
            validation_status=validation_status,
            repair_attempts=repair_attempts,
            extracted_document=safe_doc_dict,
            validation_error=None,
            compliance_answer=compliance_answer,
            tools_called=tools_called,
            citations=citations,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            degraded=False,
            pii_redacted_count=pii_res.total_redactions,
            pii_types=dict(pii_res.counts_by_type),
            injection_blocked=False,
            document_injection_detected=doc_inj_detected,
            latency_breakdown=lat,
            cost_breakdown=cost,
            spans=spans,
        )
