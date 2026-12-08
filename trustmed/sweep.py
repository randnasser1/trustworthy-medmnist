"""Run several experiments over several seeds, then aggregate them.

    python -m trustmed.sweep --plan configs/full_study.yaml
    python -m trustmed.sweep --plan configs/full_study.yaml --only bloodmnist_28_resnet18

A plan names experiment groups (a config plus overrides) and the seeds to run
each with. Run k of group g writes to <output_dir>/<g>/seed<k>/. Finished runs
are marked with a ``.complete`` file and skipped, so an interrupted sweep
resumes where it stopped; a failing run is logged and the sweep moves on.
When every run is done, ``trustmed.report`` aggregates them into <report_dir>.
"""

from __future__ import annotations

import argparse
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import yaml

from .config import Config, load_config

PLAN_KEYS = {"output_dir", "report_dir", "seeds", "set", "gradcam_seed", "recipes", "experiments"}
EXPERIMENT_KEYS = {"group", "config", "recipe", "set"}
COMPLETE = ".complete"


@dataclass
class Experiment:
    group: str
    config: Path
    overrides: List[str] = field(default_factory=list)


@dataclass
class Plan:
    output_dir: str = "runs"
    report_dir: str = "report"
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    overrides: List[str] = field(default_factory=list)  # applied to every run
    gradcam_seed: Optional[int] = 0  # Grad-CAM figure for this seed of each ResNet group
    experiments: List[Experiment] = field(default_factory=list)


def load_plan(path: str | Path) -> Plan:
    """Read a plan. Config paths are relative to the plan file's folder."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown = set(raw) - PLAN_KEYS
    if unknown:
        raise KeyError(f"Unknown plan keys {sorted(unknown)}; allowed: {sorted(PLAN_KEYS)}")
    recipes = raw.get("recipes", {}) or {}
    experiments = []
    for entry in raw.get("experiments", []):
        bad = set(entry) - EXPERIMENT_KEYS
        if bad:
            raise KeyError(f"Unknown experiment keys {sorted(bad)} in {entry.get('group')}")
        overrides = []
        if entry.get("recipe"):
            if entry["recipe"] not in recipes:
                raise KeyError(f"Unknown recipe {entry['recipe']!r}; defined: {sorted(recipes)}")
            overrides += list(recipes[entry["recipe"]])
        overrides += list(entry.get("set", []))
        experiments.append(Experiment(entry["group"], path.parent / entry["config"], overrides))
    groups = [e.group for e in experiments]
    if len(set(groups)) != len(groups):
        raise ValueError(f"Experiment groups must be unique: {groups}")
    return Plan(
        output_dir=raw.get("output_dir", "runs"),
        report_dir=raw.get("report_dir", "report"),
        seeds=list(raw.get("seeds", [0, 1, 2])),
        overrides=list(raw.get("set", []) or []),
        gradcam_seed=raw.get("gradcam_seed", 0),
        experiments=experiments,
    )


def run_config(plan: Plan, experiment: Experiment, seed: int) -> Config:
    overrides = plan.overrides + experiment.overrides + [
        f"seed={seed}",
        f"name=seed{seed}",
        f"output_dir={(Path(plan.output_dir) / experiment.group).as_posix()}",
    ]
    cfg = load_config(experiment.config, overrides)
    if plan.gradcam_seed == seed and cfg.model.arch == "resnet18":
        cfg.eval.gradcam = True
    return cfg


def run_sweep(
    plan: Plan,
    only: Optional[Sequence[str]] = None,
    log: Callable[[str], None] = print,
) -> List[dict]:
    """Run every (experiment, seed) not yet complete. Returns one status row per run."""
    from .run import run_experiment  # imported here so loading a plan stays cheap

    import matplotlib.pyplot as plt
    import torch

    selected = [e for e in plan.experiments if not only or e.group in only]
    total = len(selected) * len(plan.seeds)
    statuses, done = [], 0
    sweep_start = time.time()
    for experiment in selected:
        for seed in plan.seeds:
            done += 1
            cfg = run_config(plan, experiment, seed)
            marker = cfg.run_dir / COMPLETE
            header = f"[{done}/{total}] {experiment.group} seed {seed}"
            if marker.exists():
                log(f"{header}: already complete, skipped")
                statuses.append({"group": experiment.group, "seed": seed, "status": "skipped"})
                continue
            log(f"\n{'=' * 72}\n{header}\n{'=' * 72}")
            start = time.time()
            try:
                run_experiment(cfg, log=log)
                marker.write_text("ok\n")
                status = "ok"
            except Exception:  # keep going: one failure should not cost the whole sweep
                log(f"{header} FAILED:\n{traceback.format_exc()}")
                status = "failed"
            finally:
                plt.close("all")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            minutes = (time.time() - start) / 60
            log(f"{header}: {status} in {minutes:.1f} min (sweep {(time.time() - sweep_start) / 60:.1f} min)")
            statuses.append(
                {"group": experiment.group, "seed": seed, "status": status, "minutes": round(minutes, 2)}
            )
    return statuses


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", default="configs/full_study.yaml")
    parser.add_argument("--only", nargs="*", default=None, metavar="GROUP", help="run only these groups")
    parser.add_argument("--no-report", action="store_true", help="skip aggregation at the end")
    args = parser.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    plan = load_plan(args.plan)
    Path(plan.output_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(plan.output_dir) / "sweep_log.txt"

    def log(message: str) -> None:
        print(message, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(message + "\n")

    statuses = run_sweep(plan, args.only, log)
    failed = [s for s in statuses if s["status"] == "failed"]
    log(f"\nSweep finished: {len(statuses) - len(failed)} ok or skipped, {len(failed)} failed")
    if not args.no_report:
        from .report import build_report

        build_report(plan.output_dir, plan.report_dir, log=log)


if __name__ == "__main__":
    main()
