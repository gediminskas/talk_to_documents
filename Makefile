.PHONY: ctx-db readme-results tf-fmt tf-validate ui app app-down docker-build ask chat stats eval-agent trace-check mcp mcp-smoke up down db-init test test-int test-model test-llm test-all lint fmt \
	draft-questions eval-validate eval-retrieval eval

up:
	docker compose up -d db

down:
	docker compose down

db-init:
	uv run ttd db init

# unit tests only: no database, no model download
test:
	uv run pytest

# needs the Postgres container (make up)
test-int:
	uv run pytest -m integration

# runs the real embedding model; about 2.2 GB download on first run
test-model:
	uv run pytest -m model

# calls your real LLM server (LLM_* in .env)
test-llm:
	uv run pytest -m llm

test-all:
	uv run pytest -m ""

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

# --- evaluation (Day 3) ---

# draft candidate questions with the LLM (you must review them by hand)
draft-questions:
	uv run python -m eval.draft_questions

# check eval/questions.jsonl against the database and the corpus files
eval-validate:
	uv run python -m eval.validate_dataset

# retrieval metrics for all configurations, no LLM needed
eval-retrieval:
	uv run python -m eval.run_eval --no-generate

# everything: retrieval plus generated answers and judging
eval:
	uv run python -m eval.run_eval --generate

# --- MCP server (Day 4) ---

# run the server on stdio (normally a client such as Claude Desktop starts it for you)
mcp:
	uv run python -m talk_to_documents.mcp_server

# start the server as a subprocess and call its tools, the way a client would
mcp-smoke:
	uv run python scripts/mcp_smoke.py

# --- agent (Day 5) ---

# one question through the agent; usage: make ask Q="how long are backups kept?"
ask:
	uv run ttd ask "$(Q)" --steps

# interactive chat (/save stores the chat, /quit leaves)
chat:
	uv run ttd chat

# latency, cost and outcomes of the questions asked so far
stats:
	uv run ttd stats

# the question set through the agent, judged, compared with single-shot configuration D
eval-agent:
	uv run python -m eval.run_agent

# check the tracing wiring against a local stand-in for LangSmith (no account needed)
trace-check:
	uv run python scripts/trace_check.py

# --- web UI and Docker (Day 6) ---

# the web page on your machine (http://localhost:8501); needs make up
ui:
	uv run ttd ui

# database plus web UI in containers (make up stays database-only)
app:
	docker compose up -d --build db app

app-down:
	docker compose stop app

docker-build:
	docker build -t talk-to-documents .

# --- release (Day 7) ---

# paste results/eval.md and results/agent.md into the README results section
readme-results:
	uv run python -m eval.readme_results

tf-fmt:
	terraform -chdir=infra/terraform fmt -recursive

tf-validate:
	terraform -chdir=infra/terraform init -backend=false
	terraform -chdir=infra/terraform validate

# create the second database used for contextual ingest (config E); safe to run twice
ctx-db:
	docker compose exec -T db psql -U ttd -d postgres -c "CREATE DATABASE ttd_ctx" || true
