from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from mylib import load_config, parse_config_args, resolve_path  # type: ignore

from src.fft.generate_trial_configs import generate_all_configs
from src.fft.pipeline_utils import DEFAULT_BATCH_DIR, DEFAULT_CONFIG_PATH
from src.fft.run_pipeline import run_pipeline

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
