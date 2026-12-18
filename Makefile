.PHONY: install generate ingest api frontend start test clean

PYTHON ?= .venv/Scripts/python.exe
PIP ?= .venv/Scripts/pip.exe

install:
	$(PIP) install -r requirements.txt

generate:
	$(PYTHON) scripts/generate_synthetic_data.py

ingest:
	$(PYTHON) scripts/ingest.py

api:
	$(PYTHON) -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000

frontend:
	$(PYTHON) -m streamlit run frontend/streamlit_app.py --server.port 8501

start:
	$(PYTHON) -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000 & \
	$(PYTHON) -m streamlit run frontend/streamlit_app.py --server.port 8501

test:
	$(PYTHON) -m pytest -v

clean:
	rm -rf data/chroma_db data/interview_coach.db data/analytics
