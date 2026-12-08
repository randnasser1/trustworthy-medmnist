# Trustworthy MedMNIST: calibration under distribution shift

When a medical image classifier is accurate, is it also honest about its uncertainty? And does that still hold when the images shift?

This repository trains a ResNet-18 on [MedMNIST](https://medmnist.com/). It measures calibration on the clean test set, then on the same test set degraded by blur, noise, contrast loss and JPEG compression at five severities. Three ways of producing probabilities are compared: the plain softmax, temperature scaling, and Monte Carlo dropout. Everything runs on a free Kaggle or Colab GPU.

## Results

### BloodMNIST, 28 px

This is a single run with seed 0. The ResNet-18 was trained from scratch for 30 epochs on a Kaggle T4, which took 2.4 minutes. Evaluating all 21 test conditions (clean, plus 4 corruptions at 5 severities) took 6 more minutes. The executed notebook, with every output, is [results/bloodmnist_28/kaggle_t4_run.ipynb](results/bloodmnist_28/kaggle_t4_run.ipynb).

BloodMNIST has 8 blood-cell classes, split into 11,959 training, 1,712 validation and 3,421 test images.

**Clean test set**

| Method | Accuracy | ECE | ECE (equal-mass bins) | NLL | Brier |
|---|---:|---:|---:|---:|---:|
| Softmax | 97.5% | 0.66% | 0.52% | 0.085 | 0.039 |
| Temperature scaling (*T* = 1.08) | 97.5% | 0.52% | 0.33% | 0.084 | 0.039 |
| MC dropout (20 passes) | 97.5% | 0.42% | 0.35% | 0.083 | 0.039 |

For reference, the [MedMNIST v2 benchmark](https://medmnist.com/) lists 95.8% test accuracy for ResNet-18 at 28 px on BloodMNIST. The training recipe here is different (augmentation, SGD with cosine decay, dropout), so the two numbers are not a controlled comparison.

**Under shift, averaged over the four corruptions**

| Severity | Accuracy | ECE: softmax | ECE: TS | ECE: MC dropout | NLL: softmax | NLL: TS | NLL: MC dropout |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 97.5% | 0.7% | 0.5% | 0.4% | 0.08 | 0.08 | 0.08 |
| 1 | 83.5% | 12.8% | 12.4% | 12.1% | 1.19 | 1.11 | 1.11 |
| 2 | 67.7% | 26.1% | 25.5% | 25.3% | 3.02 | 2.80 | 2.82 |
| 3 | 56.8% | 35.6% | 34.9% | 34.6% | 4.32 | 4.00 | 4.07 |
| 4 | 44.8% | 45.9% | 45.2% | 44.5% | 6.45 | 5.98 | 6.08 |
| 5 | 31.3% | 59.7% | 59.0% | 58.4% | 9.21 | 8.60 | 8.70 |

The accuracy column is the softmax model's. Temperature scaling leaves accuracy unchanged, and MC dropout stays within 0.4 points of it at every severity.

**Accuracy by corruption (softmax)**

| Corruption | Severity 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Gaussian blur | 93.1% | 81.5% | 73.0% | 61.5% | 51.9% |
| Gaussian noise | 95.8% | 80.3% | 42.4% | 20.6% | 12.1% |
| Contrast | 47.8% | 22.7% | 21.3% | 18.2% | 15.0% |
| JPEG | 97.1% | 86.2% | 90.7% | 78.8% | 46.3% |

![Accuracy, ECE and NLL against corruption severity for each corruption and method](results/bloodmnist_28/figures/metrics_vs_severity.png)

<img src="results/bloodmnist_28/figures/reliability_shift.png" width="640" alt="Reliability diagrams for the clean test set and each corruption at severity 3, for the softmax, temperature scaling and MC dropout">

**What this run shows**

1. **On clean data the model is already well calibrated, so there is little to fix.** ECE is 0.66%. The fitted temperature is 1.08: temperature scaling lowers ECE by 0.14 points and MC dropout by 0.24 points.
2. **Under shift, accuracy falls much faster than confidence.** At severity 3, mean accuracy is 56.8% and mean ECE is 35.6%. In the reliability diagrams at that severity, the fullest bin for every corruption is still the top one (confidence above 93%). For contrast, accuracy in that bin is only about 20%.
3. **Neither temperature scaling nor MC dropout fixes this.** Averaged over the corruptions, temperature scaling lowers ECE by 0.4–0.8 points and MC dropout by 0.8–1.4 points, while ECE itself is 13–60%. Both cut NLL by 5.5–7.4%. This agrees with Ovadia et al. (2019): calibration fitted on in-distribution validation data does not carry over to shifted data.
4. **The model is far more sensitive to contrast than to the other corruptions.** Lowering contrast by 25% (severity 1) drops accuracy from 97.5% to 47.8%. That corruption changes the pixels by about as much as the mildest Gaussian noise does: the root-mean-square change over the test images, with intensities in [0, 1], is 0.047 for contrast and 0.039 for noise. The noise costs only 1.7 points. Training used crops and flips only, with no colour or brightness augmentation. Whether adding that augmentation removes the sensitivity has not been tested.
5. **JPEG accuracy does not fall steadily with severity.** Quality 50 gives 86.2% and quality 30 gives 90.7%, even though quality 30 changes the pixels more (RMS 0.040 against 0.035). So the type of artefact matters, not only its size. The cause has not been investigated.

**Limits.** This is one seed, one dataset and one architecture. Temperature scaling and MC dropout differ by at most 1.4 ECE points, and seed-to-seed variation has not been measured, so this run does not show that one method is better than the other. DermaMNIST and PneumoniaMNIST have configs but have not been run yet.

## Quickstart

### Kaggle

1. **Create → New notebook → File → Import notebook**, then upload [`notebooks/trustworthy_medmnist.ipynb`](notebooks/trustworthy_medmnist.ipynb) or paste its GitHub URL.
2. In the notebook settings, set **Accelerator** to **GPU T4** and turn **Internet** on. Internet is needed to install `medmnist` and download the data.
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
pytest
```

## What a run produces

Everything goes to `runs/<name>/`:

| File | Contents |
|---|---|
| `config.yaml` | The resolved configuration, overrides included |
| `model.pt` | Trained weights |
| `history.csv` | Loss and accuracy per epoch, train and validation |
| `temperature.json` | Fitted temperature; validation NLL and ECE before and after |
| `results.csv` | One row per corruption × severity × method: accuracy, ECE, equal-mass ECE, NLL, Brier score, mean confidence |
| `predictions.npz` | Predicted probabilities for every condition and method, plus the labels |
| `figures/` | Training curves, corruption examples, reliability diagrams (clean and shifted), metrics against severity |

`predictions.npz` keeps the full probability vectors so that later analyses, such as AUROC or selective prediction, can be computed without re-running the models.

## Method

**Data.** MedMNIST v2 through the `medmnist` package, using the official train, validation and test splits. The validation split is used only to fit the temperature. Configs are included for BloodMNIST (blood-cell microscopy, the default), DermaMNIST (dermatoscopy) and PneumoniaMNIST (chest X-ray). Any other 2D single-label dataset works through `data.name`, at 28, 64, 128 or 224 px through `data.size`. ChestMNIST is multi-label and is not supported.

**Model and training.** torchvision ResNet-18, trained from scratch. At 28 px the stem is a 3×3 convolution without max-pooling. There is dropout after each residual stage (p = 0.05) and before the classifier (p = 0.2). Training uses SGD with Nesterov momentum 0.9, learning rate 0.05 (one epoch of linear warmup, then cosine decay), weight decay 5e-4, batch size 128, 30 epochs, and mixed precision on GPU. Augmentation is a random crop plus flips; flips are turned off where left and right carry meaning, as in chest X-rays. There is no label smoothing, mixup or early stopping, since each of these changes calibration by itself.

**Shift.** Corruption types follow ImageNet-C (Hendrycks & Dietterich, 2019), with strengths adapted to small images. Blur is defined at 28 px and scaled with image size, so a given severity is the same optical blur at every resolution.

| Corruption | Stands in for | Severity 1 → 5 |
|---|---|---|
| Gaussian blur | Defocus, motion, low resolution | σ = 0.5, 0.75, 1.0, 1.25, 1.5 px at 28 px |
| Gaussian noise | Sensor or low-dose noise | std = 0.04, 0.08, 0.12, 0.16, 0.20 (intensities in [0, 1]) |
| Contrast | Exposure and windowing differences | factor = 0.75, 0.5, 0.4, 0.3, 0.15 |
| JPEG | Lossy storage and transfer | quality = 75, 50, 30, 20, 10 |

The parameters are in [`trustmed/corruptions.py`](trustmed/corruptions.py). Corruptions are deterministic for a given seed, so every method sees identical images.

**Uncertainty methods.** All three use the same trained weights.

- *Baseline*: softmax of the network with dropout off.
- *Temperature scaling* (Guo et al., 2017): logits divided by one temperature, fitted by L-BFGS to minimise NLL on the clean validation set. It is then applied unchanged to the shifted test sets, as it would be in deployment.
- *MC dropout* (Gal & Ghahramani, 2016): the mean softmax over 20 forward passes with dropout on and batch norm in eval mode.

**Metrics.** Accuracy; top-label ECE with 15 equal-width bins, plus an equal-mass version as a check on binning (Nixon et al., 2019); negative log-likelihood; Brier score; and reliability diagrams with a per-bin count strip.

## Repository layout

```
configs/                  experiment configs (YAML)
notebooks/                end-to-end Kaggle/Colab notebook
results/bloodmnist_28/    executed Kaggle notebook and figures from the reported run
trustmed/
  config.py               dataclass config, YAML loading, key=value overrides
  data.py                 MedMNIST loading, in-memory batching, GPU augmentation
  corruptions.py          blur, noise, contrast, JPEG at five severities
  models.py               ResNet-18 with dropout; MC-dropout switch
  train.py                training loop
  calibration.py          ECE, reliability bins, NLL, Brier, temperature scaling
  evaluate.py             clean and shifted evaluation of all methods
  plots.py                figures
  run.py                  one-command pipeline (python -m trustmed.run)
tests/                    unit tests (CPU, no download needed)
```

## Next steps

- [x] Full run on BloodMNIST, with results in this README
- [ ] Full runs on DermaMNIST and PneumoniaMNIST
- [ ] Repeat each run with at least 3 seeds, to put error bars on the ECE differences
- [ ] Colour and brightness augmentation, to test whether it removes the contrast sensitivity
- [ ] Deep ensembles (3–5 seeds)
- [ ] Small ViT baseline
- [ ] AUROC for flagging misclassified and out-of-distribution images; selective-prediction curve
- [ ] Grad-CAM examples of correct and incorrect predictions
- [ ] Resolution shift (MedMNIST+ at 64–224 px) and cross-source chest X-ray shift

## References

- Gal, Y. & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: representing model uncertainty in deep learning. *ICML*.
- Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
- Hendrycks, D. & Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. *ICLR*.
- Nixon, J., Dusenberry, M., Zhang, L., Jerfel, G. & Tran, D. (2019). Measuring calibration in deep learning. *CVPR Workshops*.
- Ovadia, Y. et al. (2019). Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. *NeurIPS*.
- Yang, J. et al. (2023). MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*.

If you use the data, cite MedMNIST v2 and the source dataset of each MedMNIST subset, as the MedMNIST authors ask.
