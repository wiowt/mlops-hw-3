PROFILE ?= cpu
CONFIG ?= baseline
CONCURRENCY ?= 4
export CONFIG PROFILE
PY_IMAGE = python:3.12-slim@sha256:a0f57064cbdcd6285fa45f51237ab0b35ea8ebaed06a1f5973e89e19dfb86704
LOCAL = docker run --rm --user $(shell id -u):$(shell id -g) -v "$(CURDIR):/work" -w /work $(PY_IMAGE) python -B
DC = docker compose -f compose.yaml $(if $(filter gpu,$(PROFILE)),-f gpu.yaml)
RUN = $(DC) run --rm --no-deps --user $(shell id -u):$(shell id -g) agent
OUT ?= results/$(CONFIG)
.PHONY: build up health seed test eval dev load down clean traces demo release rollback

.env:
	$(LOCAL) tools/setup.py

build: .env
	mkdir -p results models
	$(DC) build agent

up: build
	docker run --rm --user $(shell id -u):$(shell id -g) -v "$(CURDIR)/models:/work/models" nimbus-hw3:1 python tools/assets.py $(PROFILE)
	$(DC) up -d --wait --no-build

health seed traces demo:
	$(DC) exec -T --user $(shell id -u):$(shell id -g) agent python -m app.client $@

test: build
	$(DC) up -d --wait db
	docker run --rm --user $(shell id -u):$(shell id -g) -v "$(CURDIR)/models:/work/models" nimbus-hw3:1 python tools/assets.py test
	$(RUN) $(if $(EXPORT_SAMPLES),env EXPORT_SAMPLES=1) python -m pytest -q -p no:cacheprovider

eval dev:
	$(RUN) python -m app.bench $(if $(filter dev,$@),dev,eval) $(OUT)/$@

load:
	$(RUN) python -m app.load $(CONCURRENCY) $(OUT)/load

release: test
	$(DC) up -d --no-build --wait agent

rollback:
	$(MAKE) release CONFIG=baseline

down:
	$(DC) down

clean:
	$(DC) down -v
	rm -rf -- models/cpu models/gpu models/*.tar.gz models/*.gguf models/*.partial models/e5.onnx models/tokenizer.json

PYTHON ?= python3
RESULTS ?= results
.PHONY: score pending decision rollout validate load-all

score:
	$(LOCAL) tools/score.py $(RESULTS)

pending:
	@$(LOCAL) tools/score.py $(RESULTS) --pending

decision:
	$(LOCAL) tools/decision.py $(RESULTS)

validate:
	$(LOCAL) tools/validate_data.py

rollout:
	$(PYTHON) tools/rollout.py

load-all:
	$(MAKE) load CONFIG=$(CONFIG) CONCURRENCY=1
	$(MAKE) load CONFIG=$(CONFIG) CONCURRENCY=4
	$(MAKE) load CONFIG=$(CONFIG) CONCURRENCY=8

.PHONY: walkthrough
walkthrough:
	$(RUN) python -m tools.demo

.PHONY: view
view:
	$(LOCAL) tools/view.py
