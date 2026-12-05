# Run from the repository root. Set PYTHON to your interpreter if it is not `python`.
PYTHON ?= python
family ?= vlms
model  ?= internvl

.PHONY: help train check figures
help:
	@echo "make train family=vlms model=internvl  train one model's patch from configs/<family>/<model>.yaml (GPU)"
	@echo "make check family=vlms model=internvl  load that config and print its settings, train nothing"
	@echo "make figures                           draw the patch figure and the dataset-examples figure into results/figures"

train:
	$(PYTHON) experiments/adversarial_optimization/train_patch.py --config configs/$(family)/$(model).yaml

check:
	$(PYTHON) experiments/adversarial_optimization/train_patch.py --config configs/$(family)/$(model).yaml --check

figures:
	mkdir -p results/figures
	$(PYTHON) tools/plot/fig_patches_grid.py
	$(PYTHON) tools/plot/fig_dataset_examples.py
