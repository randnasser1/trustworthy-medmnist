"""Aggregate a sweep: mean and spread over seeds, deep ensembles, tables and figures.

    python -m trustmed.report --runs runs --out report

Expects <runs>/<group>/seed<k>/ folders written by ``trustmed.sweep``. For each
group it averages every metric over seeds, builds a deep ensemble from the
seeds' softmax outputs (Lakshminarayanan et al., 2017) and scores it with the
same code, and draws the summary figures. Output in <out>/:

    clean.csv            group x method, clean test set, mean and std over seeds
    shift.csv            group x method x severity, averaged over corruption types
    per_corruption.csv   group x method x corruption x severity
    ood.csv              group x method, OOD-detection AUROC
    runs.csv             one row per run with its training time and temperature
    summary.md           the tables above, formatted for a README
    figures/             per-group and per-dataset figures
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import yaml

from .calibration import ood_auroc, risk_coverage, summarize
from .evaluate import ALL_METHODS, ENSEMBLE, METHOD_LABELS, TABLE_METRICS, load_predictions

SUMMARY_METRICS = TABLE_METRICS + ["ood_auroc"]
PERCENT = {
    "accuracy", "ece", "ece_equal_mass", "mean_confidence", "misclf_auroc", "aurc",
    "acc_cov90", "acc_cov80", "ood_auroc",
}


def variant_label(cfg: dict) -> str:
    label = {"resnet18": "ResNet-18", "vit": "ViT"}.get(cfg["model"]["arch"], cfg["model"]["arch"])
    if cfg["data"].get("color_jitter", 0) > 0:
        label += " + colour jitter"
    return label


def discover(runs_dir: str | Path) -> Dict[str, List[Path]]:
    """group -> its completed seed folders (sorted)."""
    groups: Dict[str, List[Path]] = {}
    for marker in sorted(Path(runs_dir).glob("*/seed*/.complete")):
        groups.setdefault(marker.parent.parent.name, []).append(marker.parent)
    return groups


def _read_config(run: Path) -> dict:
    return yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))


def ensemble_rows(runs: Sequence[Path], n_bins: int) -> pd.DataFrame:
    """Average the softmax outputs of the seeds' models and score the average."""
    members = [load_predictions(r / "predictions.npz") for r in runs]
    labels = members[0][1]
    if any(not np.array_equal(labels, m[1]) for m in members):
        raise ValueError("Seeds were evaluated on different test sets; cannot ensemble")
    keys = sorted({(c, s) for (c, s, m) in members[0][0] if m == "baseline"}, key=lambda k: (k[0] != "clean", k))
    rows = []
    for corruption, severity in keys:
        probs = np.mean([m[0][(corruption, severity, "baseline")] for m in members], axis=0)
        rows.append(
            {"corruption": corruption, "severity": severity, "method": ENSEMBLE, **summarize(probs, labels, n_bins)}
        )
    return pd.DataFrame(rows)


def ensemble_ood(runs: Sequence[Path]) -> Optional[float]:
    if not all((r / "ood_predictions.npz").exists() for r in runs):
        return None
    clean = np.mean([load_predictions(r / "predictions.npz")[0][("clean", 0, "baseline")] for r in runs], axis=0)
    ood = np.mean([np.load(r / "ood_predictions.npz")["baseline"] for r in runs], axis=0)
    return ood_auroc(clean, ood)


def _mean_std(df: pd.DataFrame, keys: List[str], metrics: Sequence[str]) -> pd.DataFrame:
    metrics = [m for m in metrics if m in df.columns]
    agg = df.groupby(keys, sort=False)[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{stat}" for m, stat in agg.columns]
    counts = df.groupby(keys, sort=False).size().rename("n_seeds")
    return agg.join(counts).reset_index()


def collect(runs_dir: str | Path, log: Callable[[str], None] = print) -> dict:
    """Load every completed run and the ensembles. Returns the long-form tables."""
    groups = discover(runs_dir)
    if not groups:
        raise FileNotFoundError(f"No completed runs under {runs_dir}")
    results, ood, runs_info, meta = [], [], [], {}
    for group, runs in groups.items():
        cfg = _read_config(runs[0])
        meta[group] = {
            "dataset": cfg["data"]["name"],
            "size": cfg["data"]["size"],
            "variant": variant_label(cfg),
            "ood_dataset": cfg["eval"].get("ood_dataset"),
            "runs": runs,
        }
        for run in runs:
            seed = _read_config(run)["seed"]
            r = pd.read_csv(run / "results.csv")
            r["group"], r["seed"] = group, seed
            results.append(r)
            info = {"group": group, "seed": seed}
            if (run / "history.csv").exists():
                h = pd.read_csv(run / "history.csv")
                info.update(train_minutes=h.seconds.sum() / 60, final_val_acc=h.val_acc.iloc[-1])
            if (run / "temperature.json").exists():
                info["temperature"] = json.loads((run / "temperature.json").read_text())["temperature"]
            runs_info.append(info)
            if (run / "ood.json").exists():
                scores = json.loads((run / "ood.json").read_text())["auroc"]
                ood += [{"group": group, "seed": seed, "method": m, "ood_auroc": v} for m, v in scores.items()]
        if len(runs) >= 2:
            e = ensemble_rows(runs, cfg["eval"]["n_bins"])
            e["group"], e["seed"] = group, -1
            results.append(e)
            score = ensemble_ood(runs)
            if score is not None:
                ood.append({"group": group, "seed": -1, "method": ENSEMBLE, "ood_auroc": score})
        log(f"{group}: {len(runs)} seed(s)")
    return {
        "results": pd.concat(results, ignore_index=True),
        "ood": pd.DataFrame(ood),
        "runs": pd.DataFrame(runs_info),
        "meta": meta,
    }


def tables(data: dict) -> Dict[str, pd.DataFrame]:
    res = data["results"]
    clean = _mean_std(res[res.corruption == "clean"], ["group", "method"], TABLE_METRICS)
    if not data["ood"].empty:
        clean = clean.merge(_mean_std(data["ood"], ["group", "method"], ["ood_auroc"]).drop(columns="n_seeds"),
                            on=["group", "method"], how="left")
    by_seed = res.groupby(["group", "method", "seed", "severity"], sort=False)[TABLE_METRICS].mean().reset_index()
    shift = _mean_std(by_seed, ["group", "method", "severity"], TABLE_METRICS)
    per_corruption = _mean_std(res, ["group", "method", "corruption", "severity"], TABLE_METRICS)
    out = {"clean": clean, "shift": shift, "per_corruption": per_corruption, "runs": data["runs"]}
    if not data["ood"].empty:
        out["ood"] = _mean_std(data["ood"], ["group", "method"], ["ood_auroc"])
    for name, df in out.items():
        if "method" in df.columns:
            order = {m: i for i, m in enumerate(ALL_METHODS)}
            out[name] = df.sort_values(["group", "method"], key=lambda s: s.map(order) if s.name == "method" else s,
                                       kind="stable").reset_index(drop=True)
    return out


def _fmt(metric: str, mean: float, std: float) -> str:
    if pd.isna(mean):
        return "–"
    scale, digits = (100, 1) if metric in PERCENT else (1, 3)
    text = f"{mean * scale:.{digits}f}"
    if not pd.isna(std):
        text += f" ± {std * scale:.{digits}f}"
    return text + ("%" if metric in PERCENT else "")


def _markdown(df: pd.DataFrame, index: str, columns: Sequence[str], headers: Sequence[str]) -> str:
    lines = ["| " + " | ".join([index.capitalize()] + list(headers)) + " |",
             "|" + "---|" + "---:|" * len(headers)]
    for _, row in df.iterrows():
        cells = [_fmt(c, row.get(f"{c}_mean"), row.get(f"{c}_std")) for c in columns]
        lines.append("| " + " | ".join([str(row[index])] + cells) + " |")
    return "\n".join(lines)


def summary_markdown(t: Dict[str, pd.DataFrame], meta: dict, severity: int = 3) -> str:
    out = ["# Results summary", "",
           "Mean ± standard deviation over seeds. The deep ensemble averages the seeds' softmax outputs, "
           "so it is one model per group and has no spread. Shifted numbers are averaged over corruption types.", ""]
    for group, m in meta.items():
        seeds = len(m["runs"])
        out += [f"## {m['dataset']} {m['size']} px, {m['variant']} ({seeds} seed{'s' if seeds > 1 else ''})", ""]
        c = t["clean"][t["clean"].group == group].assign(method=lambda d: d.method.map(METHOD_LABELS))
        cols = ["accuracy", "ece", "nll", "misclf_auroc", "acc_cov90"]
        heads = ["Accuracy", "ECE", "NLL", "Error-detection AUROC", "Accuracy at 90% coverage"]
        if "ood_auroc_mean" in c.columns and c.ood_auroc_mean.notna().any():
            cols.append("ood_auroc")
            heads.append(f"OOD AUROC (vs {m['ood_dataset']})")
        out += ["**Clean test set**", "", _markdown(c, "method", cols, heads), ""]
        s = t["shift"][(t["shift"].group == group) & (t["shift"].severity == severity)]
        s = s.assign(method=lambda d: d.method.map(METHOD_LABELS))
        out += [f"**Severity {severity}, averaged over corruptions**", "",
                _markdown(s, "method", ["accuracy", "ece", "nll", "misclf_auroc", "acc_cov90"],
                          ["Accuracy", "ECE", "NLL", "Error-detection AUROC", "Accuracy at 90% coverage"]), ""]
    runs = t.get("runs")
    if runs is not None and not runs.empty:
        cols = [c for c in ("train_minutes", "final_val_acc", "temperature") if c in runs.columns]
        r = runs.groupby("group", sort=False)[cols].mean()
        out += ["## Runs (means over seeds)", "", "| Group | " + " | ".join(cols) + " |",
                "|---|" + "---:|" * len(cols)]
        out += [f"| {g} | " + " | ".join(f"{v:.3f}" for v in row) + " |" for g, row in r.iterrows()]
        out.append("")
    return "\n".join(out)


def _risk_curves(runs: Sequence[Path], severity: int) -> Dict[str, Dict[str, tuple]]:
    """Mean risk-coverage curves over seeds, clean and pooled over corruptions at ``severity``."""
    members = [load_predictions(r / "predictions.npz") for r in runs]
    labels = members[0][1]
    panels = {"Clean test set": [("clean", 0)]}
    shifted = sorted({(c, s) for (c, s, _) in members[0][0] if s == severity})
    if shifted:
        panels[f"Severity {severity}, all corruptions pooled"] = shifted
    curves = {}
    for title, conditions in panels.items():
        y = np.concatenate([labels] * len(conditions))
        by_method = {}
        for method in ALL_METHODS:
            source = "baseline" if method == ENSEMBLE else method
            if (conditions[0][0], conditions[0][1], source) not in members[0][0]:
                continue
            stacks = [np.concatenate([p[(c, s, source)] for c, s in conditions]) for p, _ in members]
            if method == ENSEMBLE:
                if len(members) < 2:
                    continue
                cov, risk = risk_coverage(np.mean(stacks, axis=0), y)
            else:
                pairs = [risk_coverage(p, y) for p in stacks]
                cov, risk = pairs[0][0], np.mean([r for _, r in pairs], axis=0)
            by_method[method] = (cov, risk)
        curves[title] = by_method
    return curves


def figures(t: Dict[str, pd.DataFrame], meta: dict, out_dir: Path, severity: int = 3) -> List[Path]:
    from .plots import (
        plot_risk_coverage,
        plot_severity_summary,
        plot_variant_comparison,
        save_figure,
    )
    import matplotlib.pyplot as plt

    fig_dir = out_dir / "figures"
    paths = []
    for group, m in meta.items():
        title = f"{m['dataset']} {m['size']} px, {m['variant']}"
        fig = plot_severity_summary(t["shift"][t["shift"].group == group], title=title)
        paths.append(save_figure(fig, fig_dir / f"{group}_severity.png"))
        plt.close(fig)
        fig = plot_risk_coverage(_risk_curves(m["runs"], severity))
        paths.append(save_figure(fig, fig_dir / f"{group}_risk_coverage.png"))
        plt.close(fig)
        for run in m["runs"]:
            cam = run / "figures" / "gradcam.png"
            if cam.exists():
                target = fig_dir / f"{group}_gradcam.png"
                shutil.copyfile(cam, target)
                paths.append(target)
                break

    by_dataset: Dict[tuple, List[str]] = {}
    for group, m in meta.items():
        by_dataset.setdefault((m["dataset"], m["size"]), []).append(group)
    order = ["ResNet-18", "ResNet-18 + colour jitter", "ViT"]
    for (dataset, size), groups in by_dataset.items():
        if len(groups) < 2:
            continue
        pc = t["per_corruption"]
        pc = pc[pc.group.isin(groups) & (pc.method == "baseline")].copy()
        pc["variant"] = pc.group.map({g: meta[g]["variant"] for g in groups})
        variants = sorted(pc.variant.unique(), key=lambda v: order.index(v) if v in order else len(order))
        fig = plot_variant_comparison(pc, variants[:3])
        paths.append(save_figure(fig, fig_dir / f"{dataset}_{size}_variants.png"))
        plt.close(fig)
    return paths


def build_report(runs_dir: str | Path, out_dir: str | Path, log: Callable[[str], None] = print) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = collect(runs_dir, log)
    t = tables(data)
    for name, df in t.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    (out_dir / "summary.md").write_text(summary_markdown(t, data["meta"]), encoding="utf-8")
    paths = figures(t, data["meta"], out_dir)
    log(f"Report: {len(t)} tables, {len(paths)} figures in {out_dir.resolve()}")
    return out_dir


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out", default="report")
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    build_report(args.runs, args.out)


if __name__ == "__main__":
    main()
