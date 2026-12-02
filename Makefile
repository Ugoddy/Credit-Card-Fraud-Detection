.PHONY: install train notebook api app test docker-up docker-down

install:        ## install everything for local development
	pip install -r requirements-dev.txt && pip install -e .

train:          ## (re)train the model -> models/ + reports/
	python -m fraud_detection.train

notebook:       ## re-run the notebook end to end
	jupyter nbconvert --to notebook --execute --inplace notebooks/01_fraud_detection.ipynb

api:            ## FastAPI on :8000
	uvicorn api.main:app --reload --port 8000

app:            ## Streamlit dashboard on :8501 (scores through the API)
	API_URL=http://localhost:8000 streamlit run app/streamlit_app.py

test:
	pytest

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down
