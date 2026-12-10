# Trustworthy MedMNIST: calibration under distribution shift

When a medical image classifier is accurate, is it also honest about its uncertainty? And does that still hold when the images shift?

This repository trains a ResNet-18 and a small ViT on [MedMNIST](https://medmnist.com/). It measures calibration on the clean test set, then on the same test set degraded by blur, noise, contrast loss, JPEG compression and lowered resolution at five severities. Four ways of producing probabilities are compared: the plain softmax, temperature scaling, Monte Carlo dropout and a deep ensemble. Besides calibration, it asks whether confidence is useful: can it flag the model's own mistakes, decide which cases to refer to a doctor, and spot images from a different dataset? Everything runs on a free Kaggle or Colab GPU.

## Results

The full study ([`configs/full_study.yaml`](configs/full_study.yaml)) has not run yet. It covers three datasets, ResNet-18 and ViT, three seeds each, deep ensembles, OOD detection and Grad-CAM, and its results will replace this section. The results here come from two runs of the single-run notebook on BloodMNIST at 28 px.

### Two single-seed runs: BloodMNIST, 28 px

Both runs train a ResNet-18 from scratch for 30 epochs with seed 0.

| Run | Hardware | Code version | Test conditions | Time | Outputs |
|---|---|---|---|---|---|
| CPU run, 2026-12-10 | Kaggle CPU, no GPU | Current: five corruptions, plus error-detection and selective-prediction metrics | 26 | 3.1 h training, 5.7 h evaluation | [results/bloodmnist_28_cpu/](results/bloodmnist_28_cpu/) |
| T4 run, 2026-12-08 | Kaggle T4 GPU | First version (commit `49ba56c`): four corruptions | 21 | 2.4 min training, 6 min evaluation | [results/bloodmnist_28/](results/bloodmnist_28/) |

The seed is the same, but CPU and GPU arithmetic differ, so the two runs ended up with different weights. Comparing them gives a first look at how much results vary from run to run. It does not replace the three seeds of the full study. Tables and figures come from the CPU run unless marked otherwise.

BloodMNIST has 8 blood-cell classes, split into 11,959 training, 1,712 validation and 3,421 test images.

**Clean test set**

| Method | Accuracy | ECE | ECE (equal-mass bins) | NLL | Brier | Error-detection AUROC | Accuracy at 90% coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Softmax | 97.3% | 0.78% | 0.69% | 0.086 | 0.041 | 0.951 | 99.6% |
| Temperature scaling (*T* = 1.12) | 97.3% | 0.49% | 0.38% | 0.085 | 0.041 | 0.950 | 99.6% |
| MC dropout (20 passes) | 97.3% | 0.49% | 0.51% | 0.084 | 0.040 | 0.953 | 99.6% |

Error-detection AUROC measures how well confidence separates the model's wrong predictions from its right ones: 0.5 is chance and 1.0 is perfect. Accuracy at 90% coverage is the accuracy on the 90% of test images the model is most confident about, as if the other 10% were referred to a doctor.

For reference, the [MedMNIST v2 benchmark](https://medmnist.com/) lists 95.8% test accuracy for ResNet-18 at 28 px on BloodMNIST. The training recipe here is different (augmentation, SGD with cosine decay, dropout), so the two numbers are not a controlled comparison.

**Under shift, averaged over the five corruptions**

| Severity | Accuracy | Mean confidence | ECE: softmax | ECE: TS | ECE: MC dropout | NLL: softmax | NLL: TS | NLL: MC dropout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 97.3% | 98.0% | 0.8% | 0.5% | 0.5% | 0.09 | 0.08 | 0.08 |
| 1 | 83.5% | 95.8% | 12.4% | 11.8% | 11.7% | 1.16 | 1.05 | 1.09 |
| 2 | 69.2% | 92.8% | 23.6% | 22.6% | 22.4% | 2.69 | 2.42 | 2.53 |
| 3 | 61.7% | 91.3% | 29.7% | 28.5% | 28.4% | 3.64 | 3.26 | 3.44 |
| 4 | 49.2% | 89.4% | 40.3% | 39.0% | 39.0% | 5.43 | 4.87 | 5.16 |
| 5 | 34.6% | 89.0% | 54.4% | 53.0% | 53.1% | 7.90 | 7.16 | 7.52 |

The accuracy and confidence columns are for the plain softmax. Temperature scaling does not change accuracy, and MC dropout stays within 0.6 points of the softmax at every severity.

**Does confidence flag the model's mistakes?** (softmax, averaged over the five corruptions)

| Severity | Error-detection AUROC | Accuracy, all images | Accuracy at 90% coverage | Accuracy at 80% coverage |
|---|---:|---:|---:|---:|
| clean | 0.951 | 97.3% | 99.6% | 99.8% |
| 1 | 0.869 | 83.5% | 86.6% | 88.3% |
| 2 | 0.829 | 69.2% | 72.9% | 76.1% |
| 3 | 0.775 | 61.7% | 64.7% | 67.1% |
| 4 | 0.701 | 49.2% | 51.6% | 54.4% |
| 5 | 0.623 | 34.6% | 36.1% | 37.7% |

**Accuracy by corruption** (softmax)

| Corruption | Severity 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Gaussian blur | 93.3% | 82.0% | 73.7% | 63.4% | 54.8% |
| Gaussian noise | 95.6% | 80.5% | 49.4% | 29.3% | 12.3% |
| Contrast | 47.3% | 22.4% | 20.2% | 16.5% | 12.2% |
| JPEG | 97.2% | 87.1% | 91.1% | 77.8% | 46.6% |
| Low resolution | 84.2% | 74.2% | 74.3% | 58.9% | 47.3% |

**Error-detection AUROC by corruption** (softmax)

| Corruption | Severity 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Gaussian blur | 0.92 | 0.83 | 0.76 | 0.75 | 0.76 |
| Gaussian noise | 0.93 | 0.86 | 0.78 | 0.67 | 0.62 |
| Contrast | 0.69 | 0.82 | 0.68 | 0.55 | 0.46 |
| JPEG | 0.95 | 0.87 | 0.90 | 0.77 | 0.55 |
| Low resolution | 0.85 | 0.76 | 0.77 | 0.76 | 0.73 |

![Accuracy, ECE and NLL against corruption severity for each corruption and method](results/bloodmnist_28_cpu/figures/metrics_vs_severity.png)

<img src="results/bloodmnist_28_cpu/figures/reliability_shift.png" width="640" alt="Reliability diagrams for the clean test set and each corruption at severity 3, for the softmax, temperature scaling and MC dropout">

**The two runs side by side**

| | T4 run | CPU run |
|---|---:|---:|
| Clean accuracy | 97.5% | 97.3% |
| Clean ECE, softmax | 0.66% | 0.78% |
| Fitted temperature | 1.08 | 1.12 |
| Contrast severity 1, accuracy | 47.8% | 47.3% |
| Mean accuracy over the four shared corruptions, severity 1 / 3 / 5 | 83.5% / 56.8% / 31.3% | 83.4% / 58.6% / 31.5% |
| Mean softmax ECE over the four shared corruptions, severity 3 / 5 | 35.6% / 59.7% | 32.4% / 57.8% |
| Method with the lowest shifted ECE | MC dropout at every severity | MC dropout at severities 1–3, temperature scaling at 4–5 |

**What these runs show**

1. **On clean data the model is already well calibrated, so there is little to fix.** ECE is 0.78% (0.66% in the T4 run). The fitted temperature is 1.12. Temperature scaling and MC dropout both bring ECE down to 0.49%.
2. **Under shift, accuracy falls much faster than confidence.** At severity 3, mean accuracy is 61.7% while mean confidence is still 91.3%, so mean ECE is 29.7%. In the reliability diagrams at that severity, the fullest bin for every corruption is still the top one (confidence above 93%). Contrast is the worst case: at severity 3, 64.5% of the test images get a confidence above 93%, and only 26.2% of those are classified correctly.
3. **Neither temperature scaling nor MC dropout fixes this.** Averaged over the corruptions, temperature scaling lowers ECE by 0.6–1.4 points and MC dropout by 0.7–1.3 points, while ECE itself is 12–54%. Temperature scaling cuts NLL by 9–10% and MC dropout by 5–6%. This agrees with Ovadia et al. (2019): calibration fitted on in-distribution validation data does not carry over to shifted data.
4. **Confidence ranks the model's mistakes well on clean data, and worse as the shift grows.** On the clean test set the error-detection AUROC is 0.951. Referring the 10% of images with the lowest confidence raises accuracy on the rest from 97.3% to 99.6%. Averaged over the corruptions, AUROC falls to 0.775 at severity 3 and 0.623 at severity 5, and referring 20% of the images gains only 3–7 points. Contrast is again the extreme case. At severity 1 the AUROC is 0.69, and referring the least confident 20% lifts accuracy only from 47.3% to 51.5%. At severity 5 the AUROC is 0.46, below chance: a randomly chosen wrong prediction is more likely than not to carry higher confidence than a randomly chosen right one.
5. **The contrast weakness reproduces.** Lowering contrast by 25% (severity 1) drops accuracy to 47.3%, against 47.8% in the T4 run. That corruption changes the pixels about as much as the mildest Gaussian noise does: the root-mean-square change over the test images, with intensities in [0, 1], is 0.047 for contrast and 0.039 for noise. The noise costs only 1.7 points. Training used crops and flips only. The full study adds a colour-jitter variant to test whether brightness and contrast augmentation removes the weakness.
6. **Lowering resolution costs accuracy early.** Shrinking the 28 px images to 21 px and scaling them back up (severity 1) drops accuracy to 84.2%. Severities 2 and 3 (17 px and 14 px) give almost the same accuracy: 74.2% and 74.3%.
7. **JPEG accuracy again does not fall steadily with severity.** Quality 50 gives 87.1% and quality 30 gives 91.1% (86.2% and 90.7% in the T4 run), even though quality 30 changes the pixels more (RMS 0.040 against 0.035). So the type of artefact matters, not only its size. The cause has not been investigated.

**Limits.** These are two runs with one seed, on one dataset and one architecture. Mean ECE under shift differs between them by up to 3.2 points, and the ranking of temperature scaling against MC dropout changed between them, so they do not show that either method is better. OOD detection, deep ensembles, the ViT, DermaMNIST and PneumoniaMNIST are all part of the full study, which has not run yet.

## Quickstart

### Kaggle: the full study

[`notebooks/full_study.ipynb`](notebooks/full_study.ipynb) runs every experiment in [`configs/full_study.yaml`](configs/full_study.yaml): three datasets, ResNet-18 and ViT, colour jitter on BloodMNIST, three seeds each, then the aggregate report.

1. Import the notebook as below, set **Accelerator** to **GPU T4** and turn **Internet** on.
2. **Save Version → Save & Run All (Commit)**. It runs in the background; the estimated time on a T4 is 1.5 to 2 hours (not yet measured). It needs the GPU: on Kaggle's CPU a single BloodMNIST run took 8.9 hours, and the study has 21 runs.
3. From the finished version's **Output** tab, download `trustmed_results.zip`. It holds every run's outputs and the `report/` folder.

### Kaggle: one run, step by step

1. **Create → New notebook → File → Import notebook**, then upload [`notebooks/trustworthy_medmnist.ipynb`](notebooks/trustworthy_medmnist.ipynb) or paste its GitHub URL.
2. In the notebook settings, set **Accelerator** to **GPU T4** and turn **Internet** on. Internet is needed to install `medmnist` and download the data. Without a GPU the notebook still runs, but slowly: BloodMNIST took 8.9 hours on Kaggle's CPU.
3. Choose **Run All**. Outputs are written to `/kaggle/working/runs/bloodmnist_28/`.

The notebook clones this repository from GitHub. To run it before the repository is public, upload the repository folder as a private Kaggle dataset and attach it to the notebook; the setup cell looks for the code under `/kaggle/input` first.

### Colab

Open the notebook from GitHub (**File → Open notebook → GitHub**), switch the runtime to a T4 GPU, and run all cells.

### Command line

```bash
pip install -r requirements.txt
python -m trustmed.run --config configs/bloodmnist_28.yaml           # train, calibrate, evaluate, plot
python -m trustmed.run --config configs/dermamnist_28.yaml
python -m trustmed.run --config configs/bloodmnist_28.yaml --set name=bloodmnist_64 data.size=64
python -m trustmed.run --config configs/bloodmnist_28.yaml --eval-only  # reuse runs/<name>/model.pt
python -m trustmed.run --config configs/smoke.yaml                    # one-epoch CPU check of the pipeline
python -m trustmed.sweep --plan configs/full_study.yaml               # every experiment x 3 seeds, then the report
python -m trustmed.sweep --plan configs/smoke_study.yaml              # the same flow in miniature, on a CPU
python -m trustmed.report --runs runs --out report                    # re-aggregate finished runs
pytest
```

## What a run produces

Everything goes to `runs/<name>/`:

| File | Contents |
|---|---|
| `config.yaml` | The resolved configuration, overrides included |
| `model.pt` | Trained weights (skipped when `save_model: false`, as in the full study) |
| `history.csv` | Loss and accuracy per epoch, train and validation |
| `temperature.json` | Fitted temperature; validation NLL and ECE before and after |
| `results.csv` | One row per corruption × severity × method: accuracy, ECE, equal-mass ECE, NLL, Brier score, mean confidence, error-detection AUROC, AURC, and accuracy at 90% and 80% coverage |
| `predictions.npz` | Predicted probabilities for every condition and method, plus the labels |
| `ood.json`, `ood_predictions.npz` | OOD-detection AUROC per method, and the probabilities on the OOD images (when `eval.ood_dataset` is set) |
| `figures/` | Training curves, corruption examples, reliability diagrams (clean and shifted), metrics against severity, and Grad-CAM examples (when `eval.gradcam` is on) |

`predictions.npz` keeps the full probability vectors, which is how the report builds deep ensembles from separate runs without re-running any model.

A sweep writes each run to `runs/<group>/seed<k>/`. The report (`report/`) holds `clean.csv`, `shift.csv`, `per_corruption.csv`, `ood.csv` and `runs.csv` (mean and standard deviation over seeds, plus the ensemble), a formatted `summary.md`, and figures: metrics against severity with seed bands, risk-coverage curves, model comparisons per dataset, and Grad-CAM.

## Method

**Data.** MedMNIST v2 through the `medmnist` package, using the official train, validation and test splits. The validation split is used only to fit the temperature. Configs are included for BloodMNIST (blood-cell microscopy, the default), DermaMNIST (dermatoscopy) and PneumoniaMNIST (chest X-ray). Any other 2D single-label dataset works through `data.name`, at 28, 64, 128 or 224 px through `data.size`. ChestMNIST is multi-label and is not supported.

**Models and training.** torchvision ResNet-18, trained from scratch. At 28 px the stem is a 3×3 convolution without max-pooling. There is dropout after each residual stage (p = 0.05) and before the classifier (p = 0.2). Training uses SGD with Nesterov momentum 0.9, learning rate 0.05 (one epoch of linear warmup, then cosine decay), weight decay 5e-4, batch size 128, 30 epochs, and mixed precision on GPU. Augmentation is a random crop plus flips; flips are turned off where left and right carry meaning, as in chest X-rays. There is no label smoothing, mixup or early stopping, since each of these changes calibration by itself.

The ViT is torchvision's implementation at small scale, also trained from scratch: 4 px patches (49 tokens at 28 px), width 192, 6 layers, 3 heads, MLP width 384, dropout 0.1 inside each block and 0.2 before the classifier. It is trained with AdamW (learning rate 1e-3, weight decay 0.05, 5 warmup epochs, then cosine decay) for 60 epochs, with the same augmentation as the ResNet.

The colour-jitter variant adds per-image brightness and contrast factors drawn from U(0.6, 1.4) to the ResNet's augmentation. The contrast jitter is the same operation as the contrast corruption, so it covers corruption severity 1 (factor 0.75) but not severity 2 and beyond (0.5 to 0.15). It therefore tests both whether a known weakness can be trained away and whether that carries over to stronger shift.

**Shift.** Corruption types follow ImageNet-C (Hendrycks & Dietterich, 2019), with strengths adapted to small images. Blur is defined at 28 px and scaled with image size, so a given severity is the same optical blur at every resolution.

| Corruption | Stands in for | Severity 1 → 5 |
|---|---|---|
| Gaussian blur | Defocus and motion | σ = 0.5, 0.75, 1.0, 1.25, 1.5 px at 28 px |
| Gaussian noise | Sensor or low-dose noise | std = 0.04, 0.08, 0.12, 0.16, 0.20 (intensities in [0, 1]) |
| Contrast | Exposure and windowing differences | factor = 0.75, 0.5, 0.4, 0.3, 0.15 |
| JPEG | Lossy storage and transfer | quality = 75, 50, 30, 20, 10 |
| Low resolution | A lower-resolution scanner or camera | side length × 0.75, 0.6, 0.5, 0.4, 0.3 (area downsampling, then bilinear upsampling back) |

The parameters are in [`trustmed/corruptions.py`](trustmed/corruptions.py). Corruptions are deterministic for a given seed, so every method sees identical images.

**Uncertainty methods.** The first three use the same trained weights.

- *Baseline*: softmax of the network with dropout off.
- *Temperature scaling* (Guo et al., 2017): logits divided by one temperature, fitted by L-BFGS to minimise NLL on the clean validation set. It is then applied unchanged to the shifted test sets, as it would be in deployment.
- *MC dropout* (Gal & Ghahramani, 2016): the mean softmax over 20 forward passes with dropout on and batch norm in eval mode.
- *Deep ensemble* (Lakshminarayanan et al., 2017): the mean softmax of the three models trained with different seeds. It costs three trainings, so it is compared against the single-model methods averaged over the same three seeds.

**Metrics.** Accuracy; top-label ECE with 15 equal-width bins, plus an equal-mass version as a check on binning (Nixon et al., 2019); negative log-likelihood; Brier score; and reliability diagrams with a per-bin count strip.

Three further metrics ask whether the confidence is useful. Each uses the top-class probability as the score (Hendrycks & Gimpel, 2017), so the methods are compared on their probabilities alone.

- *Error detection*: AUROC for telling the model's correct predictions from its wrong ones by confidence. 50% means confidence carries no information about mistakes.
- *Selective prediction*: the model answers only its most confident cases and refers the rest to a doctor. The risk-coverage curve plots the error rate on the cases kept against the fraction kept. Reported as accuracy at 90% and 80% coverage, and as the area under the curve (AURC; Geifman et al., 2019).
- *Out-of-distribution detection*: AUROC for telling the clean test set from the test images of a different MedMNIST dataset: DermaMNIST for the BloodMNIST models, BloodMNIST for DermaMNIST, and BreastMNIST (ultrasound) for PneumoniaMNIST. Images are converted to the model's channel count.

**Grad-CAM** (Selvaraju et al., 2017) maps, taken at the third residual stage (7 × 7 at 28 px), are shown for random correct and the most confidently wrong predictions, on clean images and at contrast severity 1.

## Repository layout

```
configs/                  experiment configs and study plans (YAML)
notebooks/
  trustworthy_medmnist.ipynb   one run, step by step
  full_study.ipynb             every experiment x 3 seeds, then the report
results/bloodmnist_28/    executed Kaggle notebook and figures from the T4 run
results/bloodmnist_28_cpu/  metrics, log and figures from the CPU run
trustmed/
  config.py               dataclass config, YAML loading, key=value overrides
  data.py                 MedMNIST loading, in-memory batching, GPU augmentation
  corruptions.py          blur, noise, contrast, JPEG, low resolution at five severities
  models.py               ResNet-18 and small ViT with dropout; MC-dropout switch
  train.py                training loop (SGD or AdamW)
  calibration.py          ECE, reliability bins, NLL, Brier, AUROC, risk-coverage, temperature scaling
  evaluate.py             clean, shifted and OOD evaluation of all methods
  explain.py              Grad-CAM
  plots.py                figures
  run.py                  one-command pipeline (python -m trustmed.run)
  sweep.py                experiments x seeds from a plan (python -m trustmed.sweep)
  report.py               seed statistics, deep ensembles, tables, figures (python -m trustmed.report)
tests/                    unit tests (CPU, no download needed)
```

## Next steps

- [x] Two single-seed runs on BloodMNIST, with results in this README; the second also covers low resolution, error detection and selective accuracy
- [x] Implemented, results pending the full-study run:
  - DermaMNIST and PneumoniaMNIST
  - 3 seeds per setup, with error bars
  - deep ensembles
  - a small ViT
  - colour and brightness augmentation, against the contrast sensitivity
  - AUROC for flagging misclassified and out-of-distribution images
  - selective-prediction curves
  - Grad-CAM
  - low-resolution corruption
- [ ] Train at one MedMNIST+ resolution (64–224 px) and test at another
- [ ] Cross-source chest X-ray shift (train on one hospital's images, test on another's)

## References

- Gal, Y. & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: representing model uncertainty in deep learning. *ICML*.
- Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
- Dosovitskiy, A. et al. (2021). An image is worth 16x16 words: transformers for image recognition at scale. *ICLR*.
- Geifman, Y., Uziel, G. & El-Yaniv, R. (2019). Bias-reduced uncertainty estimation for deep neural classifiers. *ICLR*.
- Hendrycks, D. & Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. *ICLR*.
- Hendrycks, D. & Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. *ICLR*.
- Lakshminarayanan, B., Pritzel, A. & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *NeurIPS*.
- Nixon, J., Dusenberry, M., Zhang, L., Jerfel, G. & Tran, D. (2019). Measuring calibration in deep learning. *CVPR Workshops*.
- Ovadia, Y. et al. (2019). Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. *NeurIPS*.
- Selvaraju, R. R. et al. (2017). Grad-CAM: visual explanations from deep networks via gradient-based localization. *ICCV*.
- Yang, J. et al. (2023). MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*.

If you use the data, cite MedMNIST v2 and the source dataset of each MedMNIST subset, as the MedMNIST authors ask.
