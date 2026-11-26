# Pneumonia Detection from Chest X-Rays

A study of pneumonia classification on the NIH ChestX-ray14 dataset: exploratory analysis,
VGG16 transfer learning, a DICOM inference workflow, and a mock FDA 510(k) submission.
Capstone project for the Udacity 2D Medical Imaging course.

> **Not a medical device.** This is an academic project. The model is not FDA-cleared or
> clinically validated, its performance is weak, and it must not be used for diagnosis.

## What is in this project

| Stage | Notebook or file | Highlights |
|---|---|---|
| Exploratory analysis | [EDA.ipynb](EDA.ipynb) | Class imbalance, comorbidities, demographics, pixel intensity |
| Modelling | [Build and train model.ipynb](Build%20and%20train%20model.ipynb) | Patient-level split, four experiments, threshold selection, bootstrap intervals, Grad-CAM |
| Clinical workflow | [Inference.ipynb](Inference.ipynb) | DICOM header validation, preprocessing, inference, rejection tests |
| Regulatory documentation | [FDA_submission.pdf](reports/FDA_submission.pdf) | Intended use, algorithm design, ground truth, validation plan |

## Data

NIH ChestX-ray14: 112,120 frontal chest radiographs from 30,805 patients. Pneumonia is labelled
on 1,431 images (1.28%). Labels were text-mined from radiology reports and contain errors.

| Split | Images | Patients | Pneumonia prevalence |
|---|---:|---:|---:|
| Training | 2,002 | 1,441 | 50% |
| Validation | 1,100 | 725 | 20% |
| Test | 16,481 | 4,620 | 1.27% |

No patient appears in more than one split.

## Model

```
Chest X-ray (224 x 224, normalised with training-set mean and std)
  -> VGG16 (ImageNet weights, blocks 1-4 frozen, block 5 fine-tuned)
  -> global average pooling -> dropout 0.5
  -> dense 256 -> dropout 0.3 -> dense 64
  -> sigmoid -> threshold 0.485
```

14.86 M parameters, of which 7.23 M are trainable. Adam optimiser, binary cross-entropy,
learning-rate reduction and early stopping on class-balanced validation loss. Augmentation: small
rotations, shifts, zoom and gamma changes. No flips.

### Experiments

| Experiment | Change | Balanced validation loss | Validation ROC-AUC |
|---|---|---:|---:|
| E1 | Frozen VGG16, no augmentation | 0.6840 | 0.614 |
| E2 | + augmentation | 0.6835 | 0.622 |
| **E3 (selected)** | + fine-tune block 5 | **0.6585** | **0.661** |
| E4 | Learning rate 1e-4 to 1e-5 | 0.6615 | 0.639 |

![Training curves for all experiments](outputs/figures/training_all_experiments.png)

## Results

The threshold maximises F1 on the validation set and was then applied to the test set.
Intervals are 95% patient-level bootstrap intervals.

| Metric | Validation (20% prevalence) | Test (1.27% prevalence) |
|---|---:|---:|
| ROC-AUC | 0.661 (0.617–0.705) | 0.694 (0.655–0.733) |
| PR-AUC | 0.313 (0.260–0.382) | 0.028 (0.022–0.037) |
| Recall | 0.677 (0.595–0.756) | 0.679 (0.606–0.748) |
| Specificity | 0.581 (0.540–0.621) | 0.616 (0.591–0.641) |
| Precision | 0.288 (0.242–0.331) | 0.022 (0.018–0.027) |
| F1 | 0.404 (0.348–0.454) | 0.043 (0.035–0.052) |

![Test set ROC and precision-recall curves](outputs/figures/test_curves.png)

### Reading these numbers honestly

- **Discrimination is weak.** Validation F1 of 0.404 is only modestly above the 0.333 obtained by
  calling every image positive at that prevalence.
- **Most alerts are false.** On the test set there were 142 true positives and 6,255 false
  positives.
- **The selected model overfits** after epoch 15; the weights from the best epoch were kept.
- **The test set is not untouched.** An earlier training run was also evaluated on it
  (ROC-AUC 0.698). The stopping criterion and training length were changed afterwards, based on
  training and validation behaviour.
- **Metrics include all ages** with a valid value, including patients outside the 18–89 intended
  use range.

### Grad-CAM

![Grad-CAM heatmaps](outputs/figures/gradcam_examples.png)

Top row: images labelled pneumonia. Bottom row: images not labelled pneumonia that also scored
high. The heatmaps cover broad lung regions in both rows and do not show that the model has
learned pneumonia-specific findings.

## DICOM workflow

Inference accepts a file only if its headers describe a supported chest radiograph (digital
radiography, chest, PA or AP). On the six course test files, three were accepted and three were
rejected for body part, modality or view. All 13 robustness tests on modified headers and pixel
data behaved as expected. All three accepted files scored above the threshold.

## Repository structure

```
├── EDA.ipynb
├── Build and train model.ipynb
├── Inference.ipynb
├── pneumo_utils.py              preprocessing shared by training and inference
├── model_architecture.json
├── model_weights.h5             stored with Git LFS
├── inference_config.json        image size, normalisation constants, threshold
├── outputs/                     metrics, split lists, predictions, figures
├── reports/FDA_submission.pdf
├── scripts/                     report builder, evidence check, results packaging
├── docs/                        reproduction guide, rubric compliance
└── requirements.txt
```

## Getting started

```bash
git lfs install
git clone https://github.com/adebowalep/chest-xray-pneumonia-detection.git
cd chest-xray-pneumonia-detection
pip install -r requirements.txt
```

The saved outputs can be read without running anything. To rerun the work, follow
[docs/REPRODUCE.md](docs/REPRODUCE.md): the images and course files are not included.

## Possible improvements

None of these have been tested here.

- Resample different negative images each epoch to use more of the data.
- Pretrain on chest radiographs, for example on all 14 NIH labels, before the pneumonia task.
- Train at a higher input resolution with a deeper network such as DenseNet-121.
- Evaluate on an external dataset with radiologist-adjudicated labels.

## Acknowledgements

Data: NIH Clinical Center. X. Wang et al.,
[ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks](https://arxiv.org/abs/1705.02315),
CVPR 2017. Comparison benchmark: P. Rajpurkar et al.,
[CheXNet](https://arxiv.org/abs/1711.05225), 2017. Project brief: Udacity.

## Author

Suleiman Adebowale OJO — [@adebowalep](https://github.com/adebowalep)
