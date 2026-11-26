# Reproducing the results

All commands are run from the project root. The notebooks use paths relative to it.

## 1. Environment

Python 3.7 and a GPU are recommended.

```bash
pip install -r requirements.txt
```

## 2. Data

Neither the images nor the course-provided files are included in this repository.

| Input | Where to get it | Where to put it |
|---|---|---|
| NIH ChestX-ray14 images and `Data_Entry_2017.csv` | [NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC) | `/data`, or set `NIH_DATA_DIR` |
| `sample_labels.csv` | [NIH sample set on Kaggle](https://www.kaggle.com/nih-chest-xrays/sample) or the course workspace | project root |
| `test1.dcm` to `test6.dcm` | Udacity course workspace | project root |

The first training run downloads the ImageNet VGG16 weights. Without internet access, set
`VGG16_WEIGHTS` to a local copy of `vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5`.

## 3. Run the notebooks

Running a notebook overwrites its saved outputs and the files in `outputs/`, and retraining
replaces the committed model files. Work on a copy or a branch.

1. `EDA.ipynb`
2. `Build and train model.ipynb`
3. `Inference.ipynb`

For long training runs, execute from a terminal so a dropped browser connection does not lose output:

```bash
MALLOC_ARENA_MAX=2 nohup jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "Build and train model.ipynb" > train_run.log 2>&1 &
```

Per-epoch progress is written to `outputs/checkpoints/*.log.csv`. The recorded runtime for the
four experiments was about 40 minutes of training time on the course GPU workspace.

## 4. Rebuild the report and check evidence

```bash
python scripts/build_fda_pdf.py --author "Your Name"
```

```bash
python scripts/verify_submission.py
```

The report reads its dataset counts and performance values from `outputs/*.json`.
Its written interpretation refers to the committed run, so review the text after any retraining.
`verify_submission.py` checks that notebooks executed and evidence files exist, not their quality.
