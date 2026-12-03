from __future__ import annotations

import argparse
import copy
import itertools
from datetime import datetime
from pathlib import Path
from typing import Any

from mylib import load_config, parse_config_args, save_config  # type: ignore

from src.fft.pipeline_utils import DEFAULT_CONFIG_PATH

# Parameter axes to explore
THRESHOLDS: list[float] = [36, 45, 55]
COUNTS_LIMITS: list[int] = [5, 10]
N_SAMP_VALUES: list[int] = [512, 1024, 2048, 4096, 8192]
SIGNAL_OFFSETS: list[int] = [0, 40]

FEATURE_COMBINATIONS: dict[str, list[str]] = {
    "all": [
        "w_peak_freq",
        "centroid_freq",
        "energy",
        "p_power_1",
        "p_power_2",
        "p_power_3",
        "p_power_4",
        "p_power_5",
        "p_power_6",
    ],
    "w_peak_powers": [
        "w_peak_freq",
        "p_power_1",
        "p_power_2",
        "p_power_3",
        "p_power_4",
        "p_power_5",
        "p_power_6",
    ],
    "spec_energy": ["w_peak_freq", "centroid_freq", "p_power_1", "p_power_4", "energy"],
    "centroid_bands": ["centroid_freq", "p_power_3", "p_power_4", "energy"],
    "low_high_bands": ["centroid_freq", "p_power_1", "p_power_6", "energy"],
    "core_spectral": ["w_peak_freq", "centroid_freq", "energy"],
    "core_low": ["w_peak_freq", "p_power_1", "energy"],
    "core_high": ["w_peak_freq", "p_power_4", "energy"],
}


def _format_num(value: float) -> str:
    return str(value).replace(".", "p")


def build_trial_configs(
    base_config: dict[str, Any],
    *,
    thresholds: list[float] = THRESHOLDS,
    counts_limits: list[int] = COUNTS_LIMITS,
    n_samp_values: list[int] = N_SAMP_VALUES,
    signal_offsets: list[int] = SIGNAL_OFFSETS,
    feature_combinations: dict[str, list[str]] = FEATURE_COMBINATIONS,
    prefix: str = "exp",
) -> list[tuple[str, dict[str, Any]]]:
    """Generate `(trial_name, config_dict)` pairs for all requested parameter/feature cases."""
    generated: list[tuple[str, dict[str, Any]]] = []

    combos = itertools.product(
        thresholds,
        counts_limits,
        n_samp_values,
        signal_offsets,
        feature_combinations.items(),
    )

    for idx, (thresh, cnt, n_samp, offset, (feat_tag, feat_cols)) in enumerate(
        combos, start=1
    ):
        cfg = copy.deepcopy(base_config)

        trial_name = (
            f"{prefix}_{idx:02d}"
            f"_th{_format_num(thresh)}"
            f"_c{cnt}"
            f"_n{n_samp}"
            f"_off{offset}"
            f"_{feat_tag}"
        )
        cfg["trial_name"] = trial_name

        # Keep per-trial cached/dataset folder isolated if trial_name is part of paths
        if "trial_data_name" in cfg:
            cfg["trial_data_name"] = f"{trial_name}.joblib"

        ext_params = cfg.setdefault("extraction", {}).setdefault("parameters", {})
        ext_params["threshold"] = thresh
        ext_params["counts"] = cnt
        ext_params["N_samp"] = n_samp
        ext_params["signal_offset"] = offset

        # Feature selection and training stages should use the same features for consistency
        selected_features = list(feat_cols)

        feat_sel_cfg = cfg.setdefault("feature_selection", {})
        feat_sel_cfg["include_features"] = list(selected_features)

        training_cfg = cfg.setdefault("training", {})
        training_cfg["features"] = list(selected_features)

        res_vis_cfg = cfg.setdefault("results_visualization", {})
        res_plots_cfg = res_vis_cfg.setdefault("plots", {})
        res_plots_cfg["features_to_plot"] = list(selected_features)

        training_cfg = cfg.setdefault("training", {})
        training_cfg["features"] = list(feat_cols)

        res_vis_cfg = cfg.setdefault("results_visualization", {})
        res_plots_cfg = res_vis_cfg.setdefault("plots", {})
        res_plots_cfg["features_to_plot"] = list(feat_cols)

        generated.append((trial_name, cfg))

    return generated


def _add_extra_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-s",
        "--stages",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Space-separated stage integers to record in batch_config.json "
            "(e.g. '--stages 1 3 4 5 6'; do NOT use brackets or commas like '[1, 2, 3]'). "
            "Default: all stages [1, 2, 3, 4, 5, 6]."
        ),
    )


def generate_all_configs(
    base_config_arg: str | Path | None = None,
    stages_to_run: list[int] | None = None,
) -> list[Path]:
    """Load base config via `mylib`, write trial JSONs alongside it, and save the batch config."""
    effective_base = DEFAULT_CONFIG_PATH if base_config_arg is None else base_config_arg

    base_cfg, resolved_base_path = load_config(effective_base, return_path=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if effective_base == DEFAULT_CONFIG_PATH:
        out_dir = resolved_base_path.parent / "batch_configs"
    else:
        out_dir = resolved_base_path.parent / f"batch_configs_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    trial_pairs = build_trial_configs(base_cfg)
    saved_paths: list[Path] = []

    for trial_name, cfg in trial_pairs:
        cfg_file = out_dir / f"{trial_name}.json"
        save_config(cfg, cfg_file)
        saved_paths.append(cfg_file)

    batch_config = {
        "base_config": str(resolved_base_path),
        "dataset_name": base_cfg.get("dataset_name"),
        "stages": stages_to_run if stages_to_run is not None else [1, 2, 3, 4, 5, 6],
        "configs": [str(p) for p in saved_paths],
    }
    batch_config_path = out_dir / "batch_config.json"
    save_config(batch_config, batch_config_path)

    print(f"[INFO] Base config: {resolved_base_path}")
    print(f"[INFO] Generated {len(saved_paths)} trial configs in: {out_dir}")
    print(f"[INFO] Saved batch config to: {batch_config_path}")
    return saved_paths


def main(
    config_arg: str | Path | None = None,
    stages_to_run: list[int] | None = None,
) -> list[Path]:
    """Generate trial configs for a given base config (or `DEFAULT_CONFIG_PATH`)."""
    return generate_all_configs(
        base_config_arg=config_arg,
        stages_to_run=stages_to_run,
    )


if __name__ == "__main__":
    cli_args = parse_config_args(
        description=(
            "Generate FFT trial configuration files from a base config. "
            "Pass '-c / --config' for the base config path (default: DEFAULT_CONFIG_PATH) "
            "and '-s / --stages' as space-separated integers (e.g. '--stages 1 3 4 5 6')."
        ),
        default_config=DEFAULT_CONFIG_PATH,
        extra_args=_add_extra_args,
    )
    main(config_arg=cli_args.config, stages_to_run=cli_args.stages)
