<h1 align="center">A Unified Evaluation Framework of Physical Adversarial Robustness in the Edge VLM Era</h1>

Official code for the paper: [E. Liang, A. Luo, K. Yuan, "A Unified Evaluation Framework of Physical Adversarial Robustness in the Edge VLM Era," arXiv:2610.29196](https://arxiv.org/abs/2610.29196) (NeurIPS 2026 Workshop, VLM4RWD).

**Demo:** https://ericliang1.github.io/physical-adversarial-robustness/

## Requirements

* **Python** → `3.10+` (developed on `3.10.12`)
* **PyTorch** → `2.12.1+cu130`
* **Transformers** → `5.12.1`
* **Ultralytics** → `8.4.80`
* A CUDA GPU for training and evaluation

```bash
pip install -r requirements.txt
```

`requirements.txt` lists every package with the version the paper's numbers were produced with.

## Data

The datasets are not redistributed. Download them from their owners and place single-person images and YOLO-format
labels (`<class> xc yc w h`, normalised, one person per image) as follows:

```
data/unified_train/{images,labels}        the 1,324 training images (COCO 622, PASCAL VOC 539, AdvT-Shirt 163)
data/validation/<coco|voc|advtshirt>/{images,labels}      the 331 held-out images
data/waymo_train/{images,labels}          the 999 Waymo images (out of distribution)
```

* `data/splits/` lists the exact image file names of each split used in the paper (COCO val2017, PASCAL VOC 2007 + 2012 val, AdvT-Shirt-1K).
* `data/filterdataset.py` filters a dataset to one-person images and makes the 80/20 split; `data/make_validation_sets.py` gathers the held-out sets; `data/build_dataset.py` and `data/dataset_rules.py` apply the detector check for unannotated people.
* `data/fetch_waymo_split.py` and `data/make_waymo_split.py` build the single-pedestrian Waymo split from Waymo Open Dataset v2.

## How to reproduce

Run everything from the repository root.

1.  **Train a patch** (one model; settings in `configs/<family>/<model>.yaml`)
    ```bash
    make train family=detectors model=yolo11
    make train family=vlms model=internvl
    ```
    Models: `yolo11`, `yolo26`, `rtdetr`, `yoloworld`, `gdino_t`, `gdino_b` (detectors) and `internvl`, `qwen3`, `pali`, `lfm25`, `mcpm46` (vision-language models).
    `make check family=… model=…` prints a model's settings without training.
    `experiments/adversarial_optimization/train_all_patches.py` trains all eleven, and `select_patch_checkpoint.py` picks each released patch on a shared epoch grid.
    The eleven patches used in the paper are already in `models/<family>/patches/<model>.pt`.

2.  **Evaluate** (clean accuracy and conditional attack success, cASR)
    ```bash
    python experiments/benchmarking/clean_accuracy.py
    python experiments/benchmarking/eval_detectors.py
    python experiments/benchmarking/eval_internvl.py
    python experiments/benchmarking/eval_qwen3.py --model qwen3
    python experiments/benchmarking/eval_pali.py
    python experiments/benchmarking/eval_lfm25.py
    python experiments/benchmarking/eval_mcpm46.py
    python experiments/benchmarking/eval_prompts.py --model internvl      # prompt ablation
    ```

3.  **Build the tables**
    ```bash
    python experiments/benchmarking/publish_vlm_records.py
    python tools/tables/detector_rates.py
    python tools/tables/vlm_rates.py
    python tools/tables/omission_displacement.py --md
    python tools/tables/per_dataset_floor.py
    python tools/tables/waymo_tables.py
    ```

4.  **Draw the figures**
    ```bash
    make figures
    ```

The paper's tables are in `results/paper_tables/` (`PAPER_TABLE1.md`, `PAPER_TABLE2.md`) and its ablations in `results/tables/`.

## Repo Structure

* `/configs` → one yaml file per model (`detectors/`, `vlms/`): its trainer, patch, dataset and training settings
* `/data` → dataset build scripts and the split lists (`splits/`); the images go here
* `/models` → each model's trained patch (`<family>/patches/<model>.pt`)
* `/experiments/adversarial_optimization` → the adversarial patch optimization: `train_patch.py` and one trainer per model
* `/experiments/benchmarking` → the evaluation: cASR evaluators, clean accuracy, prompt ablation
* `/tools` → shared code, `tables/` (table builders) and `plot/` (figure scripts)
* `/results` → the paper's tables

**Status.** This is the code the paper's results were produced with, reorganised into the layout above. After the
reorganisation the training launcher (every config), the patch figure and the dataset figure were checked; the evaluators
and table builders were not re-run, and a few may still expect folders of the original layout.

## Citation

```bibtex
@article{liang2026unified,
  title={A Unified Evaluation Framework of Physical Adversarial Robustness in the Edge VLM Era},
  author={Liang, Eric and Luo, Alan and Yuan, Kaiwen},
  journal={arXiv preprint arXiv:2610.29196},
  year={2026}
}
```
