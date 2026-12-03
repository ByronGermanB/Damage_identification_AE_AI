from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

from mylib import load_config, parse_config_args, resolve_path  # type: ignore

from src.fft.generate_trial_configs import generate_all_configs
from src.fft.pipeline_utils import DEFAULT_BATCH_DIR, DEFAULT_CONFIG_PATH
from src.fft.run_pipeline import run_pipeline
from utils.paths import FIGURES_DIR

# Set to True if clicking Run in VS Code should regenerate configs first
REGENERATE_CONFIGS_FIRST: bool = False


def _add_extra_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-s",
        "--stages",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Space-separated stage integers to run per trial config "
            "(e.g. '--stages 1 3 4 5 6'; do NOT use brackets or commas like '[1, 2, 3]'). "
            "Overrides 'stages' in batch_config.json when provided."
        ),
    )
    parser.add_argument(
        "-r",
        "--regenerate",
        action="store_true",
        default=REGENERATE_CONFIGS_FIRST,
        help=(
            "Flag (no value needed): regenerate trial configs from the base config "
            "('-c / --config', or DEFAULT_CONFIG_PATH if omitted) into a new "
            "timestamped 'batch_configs_*' folder before running the batch."
        ),
    )


def _find_trial_tsne_files(dataset_name: str, trial_name: str) -> list[Path]:
    """Find t-SNE figure files for a trial under `FIGURES_DIR/<dataset_name>/trials/<trial_name>`."""
    candidate_dirs = [
        FIGURES_DIR / dataset_name / "trials" / trial_name,
        FIGURES_DIR / dataset_name / trial_name,
    ]
    matches: list[Path] = []
    for base_dir in candidate_dirs:
        if not base_dir.exists():
            continue
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.pdf", "*.svg"):
            for path in base_dir.rglob(ext):
                if "t-sne" in path.stem.lower() or "t-sne" in path.parent.name.lower():
                    matches.append(path)
        if matches:
            break
    return sorted(set(matches))


def collect_tsne_figures(
    config_paths: list[Path],
    batch_dir: Path,
    batch_cfg: dict[str, Any] | None = None,
) -> list[Path]:
    """
    Copy t-SNE figures from each trial into
    `figures/<dataset_name>/batchs/<batch_name>/tsne`.
    """
    batch_name = batch_dir.name
    copied_files: list[Path] = []
    dest_roots: set[Path] = set()

    for cfg_path in config_paths:
        if not cfg_path.exists():
            continue
        trial_cfg = load_config(cfg_path)
        dataset_name = str(
            trial_cfg.get("dataset_name") or (batch_cfg or {}).get("dataset_name") or ""
        )
        trial_name = str(trial_cfg.get("trial_name") or cfg_path.stem)
        if not dataset_name:
            continue

        dest_dir = FIGURES_DIR / dataset_name / "batchs" / batch_name / "tsne"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_roots.add(dest_dir)

        for src_fig in _find_trial_tsne_files(dataset_name, trial_name):
            # Prefix with trial_name when needed so filenames stay distinct across trials
            target_name = (
                src_fig.name
                if src_fig.name.startswith(trial_name)
                else f"{trial_name}_{src_fig.name}"
            )
            dst_fig = dest_dir / target_name
            shutil.copy2(src_fig, dst_fig)
            copied_files.append(dst_fig)

    if copied_files:
        print(
            f"[BATCH] Copied {len(copied_files)} t-SNE figure(s) to: "
            f"{', '.join(str(p) for p in sorted(dest_roots))}"
        )
    else:
        print("[BATCH] No t-SNE figures found to copy.")

    return copied_files


def run_batch(
    config_dir: str | Path | None = None,
    stages: list[int] | None = None,
    regenerate: bool = REGENERATE_CONFIGS_FIRST,
) -> None:
    """Execute `run_pipeline` across all trial configs in a batch folder, continuing past errors."""
    resolved_dir = resolve_path(DEFAULT_BATCH_DIR if config_dir is None else config_dir)

    if regenerate:
        base_config_target = (
            resolved_dir if resolved_dir.is_file() else DEFAULT_CONFIG_PATH
        )
        generated_paths = generate_all_configs(
            base_config_arg=base_config_target,
            stages_to_run=stages,
        )
        if generated_paths:
            resolved_dir = generated_paths[0].parent

    batch_config_path = resolved_dir / "batch_config.json"

    batch_cfg = load_config(batch_config_path)
    config_paths = [resolve_path(p) for p in batch_cfg.get("configs", [])]

    if stages is not None:
        print(f"[BATCH] Overriding stages from command line: {stages}")
        effective_stages = stages
    else:
        effective_stages = batch_cfg.get("stages")

    total = len(config_paths)
    print(
        f"[BATCH] Starting batch execution for {total} config(s) from '{resolved_dir}'..."
    )
    if effective_stages is not None:
        print(f"[BATCH] Stages per config: {effective_stages}")

    failures: list[tuple[Path, str]] = []
    for idx, cfg_path in enumerate(config_paths, start=1):
        print(
            f"\n==================== [{idx}/{total}] {cfg_path.name} ===================="
        )
        try:
            run_pipeline(config_arg=cfg_path, stages=effective_stages)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"[ERROR] Failed on '{cfg_path.name}': {exc}")
            failures.append((cfg_path, str(exc)))

    collect_tsne_figures(
        config_paths=config_paths,
        batch_dir=resolved_dir,
        batch_cfg=batch_cfg,
    )

    print(
        f"\n[BATCH] Finished. Succeeded: {total - len(failures)}/{total}, Failed: {len(failures)}"
    )
    for failed_path, err_msg in failures:
        print(f"  - {failed_path.name}: {err_msg}")


def main(
    config_dir: str | Path | None = None,
    stages: list[int] | None = None,
    regenerate: bool = REGENERATE_CONFIGS_FIRST,
) -> None:
    """Entry point for running a batch folder of trial configurations."""
    run_batch(
        config_dir=config_dir,
        stages=stages,
        regenerate=regenerate,
    )


if __name__ == "__main__":
    cli_args: Any = parse_config_args(
        description=(
            "Run batch FFT pipeline across trial configs generated from a base config. \n"
            "Pass '-c / --config' for the directory of the batch config (default: DEFAULT_BATCH_DIR),  "
            "if ``-r / --regenerate` is used, this should be the base config path instead). "
        ),
        default_config=DEFAULT_BATCH_DIR,
        extra_args=_add_extra_args,
    )
    main(
        config_dir=cli_args.config,
        stages=cli_args.stages,
        regenerate=cli_args.regenerate,
    )
