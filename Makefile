SHELL := /bin/bash
export PATH := /opt/homebrew/bin:$(PATH)
.PHONY: help start_app build_frontend start_backend start_frontend diagrams test clean

help:
	@echo "PRISM Studio Command Center"
	@echo "==========================="
	@echo "make start_app       : Build and launch both backend (8000) and frontend (5173)"
	@echo "make build_frontend  : Compile React/Vite production bundle to frontend/dist"
	@echo "make start_backend   : Start FastAPI backend server on http://127.0.0.1:8000"
	@echo "make start_frontend  : Start Vite development server on http://localhost:5173"
	@echo "make diagrams        : Compile D2 diagrams into light/dark SVGs (requires d2)"
	@echo "make test            : Run full suite of automated tests via uv"
	@echo "make clean           : Remove temporary caches and build artifacts"

build_frontend:
	@echo "Building React Vite production bundle..."
	@cd frontend && ./node_modules/.bin/vite build

start_frontend:
	@lsof -ti:5173 | xargs kill -9 2>/dev/null || true
	@echo "Starting Vite frontend server on http://localhost:5173..."
	@cd frontend && ./node_modules/.bin/vite --host

start_backend:
	@lsof -ti:8000 | xargs kill -9 2>/dev/null || true
	@echo "Starting PRISM FastAPI backend on http://127.0.0.1:8000..."
	@uv run --no-sync uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

start_app: build_frontend
	@lsof -ti:8000 | xargs kill -9 2>/dev/null || true
	@lsof -ti:5173 | xargs kill -9 2>/dev/null || true
	@echo "=========================================================="
	@echo "Starting PRISM Studio (Backend + Frontend)..."
	@echo "Backend API & UI:  http://127.0.0.1:8000"
	@echo "Frontend Dev UI:   http://localhost:5173"
	@echo "Press Ctrl+C to terminate both services cleanly."
	@echo "=========================================================="
	@bash -c "trap 'kill 0' EXIT INT TERM; (cd frontend && ./node_modules/.bin/vite --host) & (uv run --no-sync uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload) & wait"

diagrams:
	@command -v d2 >/dev/null 2>&1 || { echo "d2 not installed. Run: brew install d2"; exit 1; }
	@for f in docs/diagrams/*.d2; do \
		base="$${f%.d2}"; \
		d2 --layout=elk --theme=0 "$$f" "$${base}.light.svg"; \
		d2 --layout=elk --theme=200 "$$f" "$${base}.dark.svg"; \
	done
	@echo "Compiled all D2 diagrams to light/dark SVGs in docs/diagrams/."

test:
	@echo "Running MVP and integration test suites..."
	@uv run --no-sync python tests/test_mvp_smoke.py
	@uv run --no-sync python tests/test_phases_3_to_6.py
	@uv run --no-sync python tests/test_enhancements.py

clean:
	@echo "Cleaning temporary files and caches..."
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
