# Multi-passage CREDIT

Train a language model to state which retrieved passages changed its answer.

Paper: [Counterfactual Labels for Faithful Source Attribution in LLMs](docs/paper.pdf)

Data: the question files of the reported runs are the release
[`data-v1`](https://github.com/Neopoleon/multi-passage-credit/releases/tag/data-v1); `make fetch-data` installs them. They
hold 51,749 candidate questions, of which the runs used 40,740 (37,740 for training, 1,000 for validation, 2,000 for testing).

![Method: label by removal, train on the labels, disclose the sources](docs/figures/method_overview.png)

A passage is *influential* if removing it changes the model's answer, and *jointly influential* if only removing it together
with one other passage does. The labels come from re-running the model with passages removed, and Qwen3-8B is fine-tuned
with LoRA to end each answer with a `RELIED ON:` line that names these passages. This extends
[CREDIT](https://github.com/stanford-oval/CREDIT) (Zhou et al., 2026) from one piece of context to several passages.

![Main result on the test split](docs/figures/fig1_main_result.png)

Test split: 2,000 questions with 3 to 5 passages each. All tables: [`results/`](results).

## Install

```bash
git clone https://github.com/Neopoleon/multi-passage-credit.git
cd multi-passage-credit
mamba env create -f environment.yml      # or: conda env create -f environment.yml
mamba activate multipassage-credit
```

Or with pip, in any Python 3.10+ environment:

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[gpu,data,figures,dev]"
```

Both install torch 2.11.0 for CUDA 12.8 (NVIDIA driver 570 or later), tested on RTX 5090 GPUs. For another driver, choose
the torch build at [pytorch.org](https://pytorch.org/get-started/locally/).

```bash
python -c "import torch; print(torch.cuda.is_available())"   # must print True
make test                                                    # unit tests; no GPU needed
```

## Run

**Quick start on one GPU** (32 GB; tested on an RTX 5090): every stage on 8 questions per split, in its own data root.

```bash
scripts/launch_local.sh dry 1 overrides=configs/paper.yaml limit=8 root=runs/dry
```

It ends with `[run] COMPLETE dry` after about 80 minutes on one RTX 5090, or 50 minutes on two (the second argument is the
number of GPUs). Log: `logs/dry.rank0.log`. Tables: `runs/dry/results/`. A run this small prints some `FAIL` lines of checks
that it reports without stopping (one optimizer step cannot show a falling loss). With `set=labeling.max_new_tokens=2048`
added, it takes about 40 minutes on one GPU, and answers cut off at that limit count as format failures. A larger `limit=`
gives a complete run at a larger scale. The models and question sources are downloaded from the Hugging Face hub on first use.

**Full protocol**, on any number of GPUs; an interrupted run continues when the same command is started again. It is sized
for a machine with many GPUs.

```bash
make fetch-data                                                           # optional: the question files of the reported runs
scripts/launch_local.sh label <gpus> overrides=configs/paper.yaml         # passages and counterfactual labels
# a person marks the 100 labels in runs/data/human_check.csv
scripts/launch_local.sh train_eval <gpus> overrides=configs/paper.yaml human_agreement=<share marked correct>
make figures                                                              # figures from results/ -> figures/
```

Single stages run with `make setup`, `data`, `label`, `check`, `sft`, `train` and `eval`.

## Documentation

- [`docs/PROTOCOL.md`](docs/PROTOCOL.md): stages, checks and conditions.
- [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md): where the code departs from the protocol, and why.
- [`docs/DATA.md`](docs/DATA.md): data sources, models, licenses and file formats.
- [`docs/CLUSTER.md`](docs/CLUSTER.md): running on several GPUs or nodes.

## Citation

```bibtex
@misc{liu2026counterfactual,
  title  = {Counterfactual Labels for Faithful Source Attribution in LLMs},
  author = {Jeff Liu and Evy Shen},
  year   = {2026},
  url    = {https://github.com/Neopoleon/multi-passage-credit}
}
```

Please also cite CREDIT (Zhou et al., 2026, [arXiv:2610.35295](https://arxiv.org/abs/2610.35295)).

## License

Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Datasets, models and model outputs keep their own licenses and terms.
