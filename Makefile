# Full pipeline on ESA-ADB Mission 1. Needs about 12 GB of RAM and 15 GB of disk.
DATA  ?= data
CACHE ?= cache/mission1
RES   ?= results/mission1
FIGS  ?= figures

.PHONY: test data prepare stage1 triage recall figures all

test:
	python -m pytest -q

data:
	python scripts/download_data.py $(DATA)

prepare:
	python scripts/prepare_mission1.py $(DATA)/ESA-Mission1 $(CACHE)

stage1:
	python scripts/run_stage1.py $(CACHE)
	python scripts/run_stage1.py $(CACHE) --no-drift

triage:
	python scripts/run_triage.py $(CACHE) $(RES)
	ARGUS_SCORES=S_nodrift.npy ARGUS_BUDGETS=all python scripts/run_triage.py $(CACHE) $(CACHE)/no_drift
	cp $(CACHE)/no_drift/key_numbers.json $(RES)/ablation_no_drift_key_numbers.json

recall:
	python scripts/run_recall.py $(CACHE) $(RES)

figures:
	python scripts/make_figures.py $(CACHE) $(RES) $(FIGS)

all: prepare stage1 triage recall figures
