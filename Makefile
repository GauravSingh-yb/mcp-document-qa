VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.PHONY: setup ingest run ask clean

setup:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "Setup complete. Run 'make ingest' next."

ingest:
	$(PYTHON) -m src.ingest

run:
	$(VENV)/bin/fastmcp run src/server.py

ask:
	@read -p "Question: " q && $(PYTHON) -m src.ask query "$$q"

clean:
	rm -rf $(VENV) vector_db/
	@echo "Cleaned virtual environment and vector database."
