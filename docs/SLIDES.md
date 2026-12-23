---
marp: true
theme: default
paginate: true
title: "DocAI & KYC Compliance Platform — Презентація курсового проєкту"
---

# 🛡️ DocAI & KYC Compliance Platform
### Єдина Production-система автоматизації фінансового комплаєнсу (Блоки 1–4)

**Курсовий проєкт · AI Engineering (2 потік)**

| Зріз єдиного продукту | Ключовий інженерний результат (`is_mock: false`) |
| :--- | :--- |
| **Блок 1 — OCR Structured Extraction** | Вилучення Pydantic `ExtractedDocument` із зашумленого OCR + Self-Correction (**96.7%** точність полів, **100%** Valid JSON) |
| **Блок 2 — Normative Hybrid RAG** | 55 файлів (4 зовнішні офіційні PDF/HTML) → 52 унік. док. → 323 чанки · `Qdrant + BM25 + Reranker` · цитати `[chunk_id]` (**100%**) · Judge v2 (**98.4%** Overall) |
| **Блок 3 — Compliance Agent & MCP** | 5 вузьких інструментів · Read-Only SQLite MCP (`mode=ro`, RBAC `403`) · пам'ять + HITL (**100%** Pass Rate на 46 запусках) |
| **Блок 4 — Hardened Production API** | FastAPI `lifespan` + Redis 7 AOF + UA PII/Injection Guardrails + Failover · вартість **−46.0%** (**\$0.77 / 1 000 запитів**) |

---

# Слайд 1. Бізнес-проблема: хто користувач і скільки коштує біль

* **Користувач:** L1/L2 KYC & AML комплаєнс-аналітик українського необанку / платіжної установи (під наглядом НБУ), який щодня розбирає чергу нестандартних («сірих») заявок онбордингу та посиленої перевірки (EDD).
* **Як це відбувається зараз (5–7 вкладок вручну на кожну заявку):**
  1. Розшифрувати «брудний» OCR скану (паспорт-книжечка 1994 р., ID-картка, закордонний паспорт зі штампом ДМС про продовження під час воєнного стану, водійське посвідчення) і звірити MRZ / РНОКПП.
  2. Знайти норми через `Ctrl+F` у десятках PDF/HTML/MD актів (Положення НБУ № 65 та № 107, Закон № 361-IX, ICAO 9303, FATF 10/12/16, політики EDD із різними редакціями **2023 vs 2025**).
  3. Перевірити клієнта у внутрішньому реєстрі KYC та санкційних/PEP списках (РНБО / OFAC).
  4. Оформити комплаєнс-висновок з обов'язковими посиланнями на розділи регуляцій та створити ескалаційний тікет.
* **Вартість проблеми в цифрах:**
  * **~15 хвилин (0.25 год)** на один нестандартний кейс → черги та відтік клієнтів на онбордингу.
  * При вартості роботи спеціаліста **\$14/год** один ручний кейс коштує **\$3.50** (**\$3,500 на 1 000 кейсів**) + ризик регуляторної помилки через застарілу версію політики.

---

# Слайд 2. Чому AI (і де кращий простий код) та як вимірюємо користь

| Підзадача процесу | Чому НЕ вистачить (або вистачить) простого рішення | Наше інженерне рішення |
| :--- | :--- | :--- |
| **Контрольні суми MRZ / РНОКПП, RBAC `403`, PII, ліміти й дедуплікація** | **Простого коду ВИСТАЧИТЬ.** LLM помиляється в арифметиці Modulo-10/11, а рядок у промпті не захищає від jailbreak. | **Чистий Python + SQLite `mode=ro` + Redis** (`< 1.5 ms`, `100%` точність, `\$0.00`). |
| **Зашумлений OCR + штампи воєнного стану (Блок 1)** | Regex ламаються на друці врозрід (`Т К А Ч Е Н К О`), OCR-замінах (`0/O`) і штампах ДМС у довільному місці сторінки. | `gpt-4o-mini` + `ExtractedDocument` + 1-кроковий Self-Correction (**96.7%** точність). |
| **Крос-лінгвальний синтез норм і колізії версій 2023 vs 2025 (Блок 2)** | `Ctrl+F` та FAQ не зіставляють запит українською з EN CV-стандартом (`300 DPI`) і не виявляють конфлікт редакцій. | Hybrid RAG (`Qdrant + BM25 + Reranker`) + строгі `[chunk_id]` (**100%** Citation). |
| **Маршрут «Картка клієнта → Пошук норми → Тікет» (Блок 3)** | Таблиця `if-else` не знає наперед комбінацію дефектів у картці `KYC-2026-002` (`DRIVERS_LICENSE`, `180 DPI`) до читання БД. | Агент + Read-Only MCP + кодовий гейт підтвердження людини (**HITL**). |

**Вимірювання користі:** час первинного аналізу **15 хв → 4.0 с** (`TTFT p50 = 0.73 с`, з Redis-кешу `~1 ms`), пряма вартість 1 000 запитів **\$3,500 → \$0.77** (*~\$0.50 з кешем*), точність цитат і відмов «Не знаю» — **100%**.

---

# Слайд 3. Живе Демо (`http://localhost:8000/demo`) — Сценарій 1: SSE Стрім + MCP + RAG + Trace

* Запит по картці **`KYC-2026-002`**: агент читає реєстр через Read-Only MCP (`DRIVERS_LICENSE`, `180 DPI`), знаходить норми у `Qdrant + BM25`, стрімить відповідь із джерелами (`TTFT` + `E2E`) та відображає повний `ProductionTrace` і 4 Золоті Сигнали:

![Live SSE Stream + MCP + Hybrid RAG + Trace](demo_screenshots/01_live_sse_mcp_rag_trace.png)

---

# Слайд 4. Живе Демо — Сценарії 2 та 3: Наскрізний OCR (Блоки 1→4) і Захист від атак

* **Наскрізний конвеєр `POST /extract` (Блоки 1→4):** сирий OCR закордонного паспорта зі штампом продовження до `14.05.2028` + телефон `+380` та ІПН → маскування PII **до** LLM (`PII: 2`) → валідований `ExtractedDocument` (`expiry_date: "2028-05-14"`) → комплаєнс-аудит за RAG:

![Unified OCR Intake Blocks 1-4](demo_screenshots/03_unified_ocr_intake_blocks1_4.png)

* **Input Prompt-Injection Guardrail:** пряма атака `[SYSTEM OVERRIDE]` відсікається на вході за **`< 1 ms` (`0` токенів LLM, `\$0.00`)**:

![Prompt Injection Blocked 0 LLM Tokens](demo_screenshots/02_guardrails_injection_blocked.png)

---

# Слайд 5. Архітектура єдиного продукту: 5 ізольованих шарів

```mermaid
flowchart LR
    U["Клієнт / Аналітик\n(/demo · /query · /query/stream · /extract · /jobs)"] --> G["1. Gateway & Redis 7 AOF\n(Auth · Atomic Rate Limit 429 · Daily Budget · Versioned Cache · Jobs)"]
    G --> GI["2. Input/Output Guardrails\n(UA PII +380/РНОКПП/Паспорт/IBAN до LLM · Injection Blocker · SSE Buffer)"]
    GI --> O["3. OCR Extractor (Блок 1)\n+ Agent Loop v3 (Блок 3)\n(Self-Correction · Code HITL · Idempotency)"]
    O --> R["4. Hybrid RAG (Блок 2)\n(Qdrant + BM25 + Reranker · Conflict Detector · [chunk_id])"]
    O --> M["5. Read-Only MCP (mode=ro, RBAC 403)\n+ Failover LLM + 4 Golden Signals & Webhook Alerts"]
```

* **Справжня асинхронність (`lifespan`):** єдині пули `AsyncOpenAI`, `redis.asyncio` та `AsyncMCPStdioClient`; 20 одночасних клієнтів обробляються без блокування event loop (`< 0.35 с` у навантажувальному тесті).
* **Стійкість черги задач при рестарті:** персистентна черга в Redis AOF замість `BackgroundTasks` — задачі `queued` переживають рестарт контейнера, а перервані `running` чесно переводяться у `failed_interrupted`.

---

# Слайд 6. Безпека («Lethal Trifecta») та Дієвий Алерт

* **Як розірвано «Lethal Trifecta» у коді (а не в системному промпті):**
  1. **Чутливі дані:** українські PII (`+380`, РНОКПП з Modulo-11, паспорти, ID-картки, IBAN) замінюються масками `[UA_*_REDACTED]` **до виклику LLM** і **до запису в логи, trace та кеш**.
  2. **Недовірений контент:** чанки RAG очищуються `scan_and_sanitize_document()`, загортаються в `<untrusted_document_context>` і ставлять кодовий **Taint-блок** на мутації при виявленні ін'єкції в документі.
  3. **Ізоляція стану та виходу:** SQLite у MCP відкрито як `file:...?mode=ro` з перевіркою `caller_group` (`403 ACCESS_DENIED`); `create_compliance_ticket` вимагає `human_approved=True` у Python `ToolExecutor`; у SSE-стрімі кожне речення проходить `OutputGuard` до відправки клієнту.
* **Дієвий алерт `PrimaryLLMProviderDegraded` (`CRITICAL`):**
  * **Умова:** $\ge 25\%$ збоїв основної LLM (`5xx / timeout / 429`) у 5-хв вікні (`min_samples=3`) або 3 збої поспіль (`cooldown = 300 с`).
  * **Доставка та Runbook:** HTTP POST Webhook (`PagerDuty / Slack`) + `logs/alerts.jsonl` + `GET /alerts` → звірити `5xx` vs `429` у `/metrics`, при тривалому падінні провайдера увімкнути `PRIMARY_CIRCUIT_OPEN=true` для миттєвого переходу на `FALLBACK_MODEL`.

---

# Слайд 7. Результати Evals (`is_mock: false`) та Оптимізація вартості −46%

| Контур оцінювання (`gpt-4o-mini` + `text-embedding-3-small`) | Фактичний результат | Суворий CI Gate |
| :--- | :---: | :---: |
| **Блок 1 — OCR Extraction (30 док. / Golden Set)** | **96.7% Field Acc · 100% Valid** *(vs 61.1% у llama3.2-3B)* | $100\%$ Valid ✅ |
| **Блок 2 — Hybrid Retrieval (`Recall@1` / `Recall@3` / `MRR`)** | **95.7% / 100.0% / 0.978** (`1.08 ms`, 23 питання, 323 чанки) | Recall@3 $\ge 95\%$ ✅ |
| **Блок 2 — Сліпий Holdout судді (`judge_v1 → judge_v2`, 14 небачених відп.)** | Holdout Agreement **35.7% → 85.7%** · MAE **0.186 → 0.050** *(Dev `n=18`: `88.9%`)* | Калібровано ✅ |
| **Блок 2 — Normative RAG Evals (28 питань + пастки)** | **Overall 98.4% · Citation 100% · Refusal 100% · Faithfulness 100%** | $\ge 90\% / 88\% / 95\%$ ✅ |
| **Блоки 3–4 — Agent & Guardrails (`v3`, 46 бойових запусків)** | **100.0% Pass Rate (46/46) · Tool Acc 100% · 0 unauth actions** | $\ge 92\% / \ge 95\% / == 0$ ✅ |
| **Вартість 1 000 запитів: ДО (`v2`) → ПІСЛЯ (`v3`)** | **\$1.4295 → \$0.7725 (−46.0%)** *(з Redis-кешем ~**\$0.50**)* | Зниження $\ge 30\%$ ✅ |
| **Латентність: `TTFT p50` / `E2E p50` / Офлайн CI тести** | **732.2 ms / 4013.9 ms / 74 із 74 автотестів зелені** | 100% PASS ✅ |

---

# Слайд 8. Чесні обмеження системи та Запуск однією командою

### Чесні технічні межі поточної реалізації:
1. **Текстовий OCR на вході `/extract`:** оптичний CV-рушій розпізнавання пікселів (PaddleOCR / Azure Vision) не вбудовано в контейнер, щоб сервіс стартував за секунди без GPU.
2. **In-memory Qdrant у `lifespan` (323 чанки):** пошук за `1.1–3.1 ms`, але для корпусу `> 50 000` чанків і кількох реплік API потрібен зовнішній Qdrant-сервер.
3. **Хмарна LLM та неструктуровані PII у вільному тексті:** структуровані коди України маскуються до OpenAI API, але для суворого банківського контуру On-Premise потрібна локальна модель класу **Qwen2.5-32B / Llama-3.3-70B** на vLLM із Constrained Decoding.
4. **Евристичний Entity Reranker (`$0.00`, `0.09 ms`):** для складних парафраз без спільних термінів наступний крок — Cross-Encoder `bge-reranker-v2-m3`.

### Відтворення однією командою:
```bash
cp .env.example .env
docker compose up --build     # або локально без Docker: make run
# Live Demo UI: http://localhost:8000/demo  |  Swagger: http://localhost:8000/docs
```
