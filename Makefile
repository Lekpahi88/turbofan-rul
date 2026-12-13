.PHONY: install test train train-all lstm serve docker

install:
	pip install -e ".[dev]" && pip install torch --index-url https://download.pytorch.org/whl/cpu

test:
	pytest -q

train:
	python -m rul.train --data data/raw --subset FD001 --model gbm

train-all:
	for m in ridge gbm; do for s in FD001 FD002 FD003 FD004; do python -m rul.train --subset $$s --model $$m; done; done

lstm:
	python -m rul.train --data data/raw --subset FD001 --model lstm --epochs 30

serve:
	MODEL_PATH=models/FD001_gbm.joblib uvicorn rul.api:app --reload

docker:
	docker build -t turbofan-rul . && docker run -p 8000:8000 turbofan-rul
