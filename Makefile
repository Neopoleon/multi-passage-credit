# The steps of docs/PROTOCOL.md on one machine, one GPU per process. On several GPUs or nodes the same functions run
# through the entry multipassage_credit.cluster (docs/CLUSTER.md).
# Data root: MULTIPASSAGE_CREDIT_ROOT (default ./runs). Config: configs/base.yaml plus CONFIG_OVERRIDES (default: the paper's runs).
PY ?= python
export MULTIPASSAGE_CREDIT_ROOT ?= $(CURDIR)/runs
export CONFIG_OVERRIDES ?= configs/paper.yaml
RESULTS ?= results/train_38k
FIGURES ?= figures
DATA_URL ?= https://github.com/Neopoleon/multi-passage-credit/releases/download/data-v1

install:    ## editable install with every extra
	$(PY) -m pip install -e ".[gpu,data,figures,dev]"
fetch-data: ## the question files of the reported runs, from the release data-v1 (DATA_URL=<other URL or a folder>)
	bash scripts/fetch_data.sh "$(DATA_URL)"
setup:      ## setup check: both models answer 10 sample prompts in the expected format
	$(PY) -m multipassage_credit.label --stage setup
data:       ## build the items (the first step selects questions anew; `make fetch-data` gives the paper's selection instead)
	test -f "$(MULTIPASSAGE_CREDIT_ROOT)/data/questions.jsonl" || $(PY) -m multipassage_credit.build_data --stage questions
	$(PY) -m multipassage_credit.build_data --stage generate
	$(PY) -m multipassage_credit.build_data --stage assemble
label:      ## counterfactual labeling
	bash scripts/local_label.sh "$(PY)"
check:      ## human check: writes data/human_check.csv, 100 labels of train for a person to mark
	$(PY) -m multipassage_credit.label --stage check --split train
sft:        ## fine-tuning sets
	$(PY) -m multipassage_credit.make_sft
train:      ## LoRA training of the seven adapters
	bash scripts/local_train.sh "$(PY)"
eval:       ## result tables, regenerated from the saved runs, labels and predictions
	$(PY) -m multipassage_credit.evaluate
figures:    ## the paper's figures from the committed result tables (RESULTS=, FIGURES=)
	$(PY) scripts/figures/plots.py $(RESULTS) $(FIGURES) notitle
	$(PY) scripts/figures/size_figure.py results/train_12k results/train_38k $(FIGURES)
	$(PY) scripts/figures/method_figure.py $(FIGURES) paper
test:
	$(PY) -m pytest -q
lint:
	ruff check .
	ruff format --check .
bundle:     ## self-contained code bundle for machines where nothing can be installed
	bash scripts/pack_bundle.sh
.PHONY: install fetch-data setup data label check sft train eval figures test lint bundle
