.PHONY: run api docker-up docker-down benchmark agent chat mcp-server agent-evals case1 step1 rag step1-rag step2-rag step3-rag step4-rag evals test clean

PYTHON = ./.venv/bin/python
PIP = ./.venv/bin/pip
UVICORN = ./.venv/bin/uvicorn

# Правило: папка .venv створюється автоматично, якщо її немає
.venv:
	@echo "==> Створення віртуального оточення .venv та встановлення залежностей..."
	python3 -m venv .venv
	$(PIP) install --upgrade pip -q
	$(PIP) install -r requirements.txt
	@touch .venv

install: .venv

# run (за замовчуванням запускає актуальний Кейс 4: Hardened Production FastAPI Gateway на порту 8000 однією командою)
run: .venv
	$(UVICORN) src.api.app:app --host 0.0.0.0 --port 8000

api: run

# docker-up / docker-down: Запуск повного продакшн-стеку (FastAPI + Redis 7 AOF) однією командою
docker-up:
	docker compose up --build

docker-down:
	docker compose down

# benchmark: Запуск продакшн-бенчмарку Кейсу 4 (TTFT, p50/p99, розклад по етапах, вартість 1000 запитів, ДО v2 vs ПІСЛЯ v3)
benchmark: .venv
	$(PYTHON) src/run_prod_benchmark.py --compare-v2-v3 --runs 2

# agent: Запуск наскрізної демонстрації Кейсу 3 (Agent + MCP Server + Memory + Feedback)
agent: .venv
	$(PYTHON) main.py --agent

# chat: Інтерактивний CLI-діалог з агентом (з живим підтвердженням HITL [y/N] та /feedback)
chat: .venv
	$(PYTHON) main.py --interactive

# mcp-server: Окремий запуск власного MCP-сервера (JSON-RPC 2.0 over stdio)
mcp-server: .venv
	$(PYTHON) -m src.mcp_server

# agent-evals: Запуск набору детермінованих задач оцінювання агента (v3 optimized + перевірка Quality Gates)
agent-evals: .venv
	$(PYTHON) src/run_agent_evals.py --prompt-version v3 --ci-mode

# case1: Запуск повної сітки експериментів Кейсу 1 (Вилучення структурованих даних з OCR)
case1: .venv
	$(PYTHON) main.py --case1

# rag: Запуск повного наскрізного циклу Кейсу 2 (RAG & Evals: Кроки 1-4)
rag: .venv
	$(PYTHON) main.py --rag

step1: .venv
	$(PYTHON) main.py --step 1

step1-rag: .venv
	$(PYTHON) src/run_step1.py

step2-rag: .venv
	$(PYTHON) src/eval_retrieval.py

step3-rag: .venv
	$(PYTHON) src/run_step3.py

step4-rag: .venv
	$(PYTHON) src/run_evals.py

# evals: Запуск повної оцінки RAG (Кейс 2) + Agent & Guardrails (Кейси 3–4) з перевіркою щільних Quality Gates
evals: .venv
	$(PYTHON) src/run_evals.py --ci-mode
	$(PYTHON) src/run_agent_evals.py --prompt-version v3 --ci-mode
	$(PYTHON) src/verify_ci_gates.py

test: .venv
	$(PYTHON) -m unittest discover tests -v

clean:
	rm -rf __pycache__ src/__pycache__ src/agent/__pycache__ src/api/__pycache__ src/guardrails/__pycache__ src/observability/__pycache__ evals/__pycache__ tests/__pycache__ .pytest_cache
