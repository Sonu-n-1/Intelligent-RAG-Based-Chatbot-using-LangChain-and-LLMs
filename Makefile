.PHONY: install ingest rebuild app cli eval test docker

install:
	pip install -r requirements.txt

ingest:
	python ingest.py

rebuild:
	python ingest.py --rebuild

app:
	streamlit run app.py

cli:
	python cli.py

eval:
	python evaluate.py

test:
	LLM_PROVIDER=fake EMBEDDING_PROVIDER=fake python -m pytest -q

docker:
	docker compose up --build
