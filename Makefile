.PHONY: train test serve ui
train:
	python -m intentlab.baseline
	python -m intentlab.train_keras
	python -m intentlab.train_torch
test:
	python -m pytest -q
serve:
	uvicorn intentlab.api:app --port 8080
ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db
