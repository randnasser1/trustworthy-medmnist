# Trustworthy MedMNIST: calibration under distribution shift

When a medical image classifier is accurate, is it also honest about its uncertainty? And does that still hold when the images shift?

This repository trains a ResNet-18 on [MedMNIST](https://medmnist.com/). It measures calibration on the clean test set, then on the same test set degraded by blur, noise, contrast loss and JPEG compression at five severities. Three ways of producing probabilities are compared: the plain softmax, temperature scaling, and Monte Carlo dropout. Everything runs on a free Kaggle or Colab GPU.

## Results

No results yet. They will be added here after the first full run on Kaggle (reliability diagrams, ECE and NLL against corruption severity, and the clean-test table).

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

- [ ] Full runs on BloodMNIST, DermaMNIST and PneumoniaMNIST, with results in this README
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
