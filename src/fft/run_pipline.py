from __future__ import annotations

import argparse
import importlib
import io
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from mylib import load_config  # type: ignore
from mylib.utils.time_report import Profiler  # type: ignore

from src.fft.pipeline_utils import DEFAULT_CONFIG_PATH
from utils.paths import RESULTS_DIR

STAGES: dict[int, tuple[str, str]] = {
    1: ("Extract Features", "src.fft.n01_feature_extraction"),
    2: ("Visualize Features", "src.fft.n02_feature_selection"),
    3: ("Train Unsupervised", "src.fft.n03_train_unsupervised"),
    4: ("Analyze Models", "src.fft.n04_model_analysis"),
    5: ("Select Model", "src.fft.n05_model_selection"),
    6: ("Visualize Results", "src.fft.n06_results_visualization"),
}


class _TeeStream(io.TextIOBase):
    """Mirror writes to an original console stream and an in-memory string buffer."""

    def __init__(self, primary: TextIO, buffer: io.StringIO) -> None:
        self._primary = primary
        self._buffer = buffer

    def write(self, s: str) -> int:
        if not s:
            return 0
        self._primary.write(s)
        self._buffer.write(s)
        return len(s)

    def flush(self) -> None:
        self._primary.flush()
        self._buffer.flush()


def _load_stage_main(module_path: str) -> Callable[[Any], None]:
    """Import a stage module and return its `main` callable."""
    module = importlib.import_module(module_path)
    main_fn = getattr(module, "main", None)
    if not callable(main_fn):
        raise TypeError(
            f"Stage module '{module_path}' does not define a callable `main`."
        )
    return main_fn


def run_pipeline(
    config_arg: str | Path | None = DEFAULT_CONFIG_PATH,
    stages: list[int] | None = None,
) -> None:
    """Run all or selected stages of the FFT clustering pipeline in order."""
    effective_config: str | Path = (
        DEFAULT_CONFIG_PATH if config_arg is None else config_arg
    )
    selected_stages = (
        sorted(STAGES.keys()) if stages is None else sorted({int(s) for s in stages})
    )

    invalid = [s for s in selected_stages if s not in STAGES]
    if invalid:
        raise ValueError(
            f"Invalid stage number(s): {invalid}. Available stages: {sorted(STAGES.keys())}."
        )

    config_data: dict[str, Any] = load_config(effective_config)
    dataset_name = str(config_data["dataset_name"])

    logs_dir = RESULTS_DIR / dataset_name / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    config_stem = Path(str(effective_config)).stem
    stages_tag = "_".join(str(s) for s in selected_stages)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"pipeline_{config_stem}_stages_{stages_tag}_{timestamp}.txt"

    log_buffer = io.StringIO()
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr

    sys.stdout = _TeeStream(orig_stdout, log_buffer)
    sys.stderr = _TeeStream(orig_stderr, log_buffer)

    try:
        profiler = Profiler()
        print(f"[INFO] Config: {effective_config}")
        print(f"[INFO] Dataset: {dataset_name}")
        print(f"[INFO] Stages to execute: {selected_stages}\n")

        for stage_num in selected_stages:
            stage_name, module_path = STAGES[stage_num]
            header = f"Stage {stage_num}: {stage_name}"
            print(f"=== {header} ===")

            stage_main = _load_stage_main(module_path)
            with profiler.section(header):
                stage_main(effective_config)

        profiler.report()
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_path.write_text(log_buffer.getvalue(), encoding="utf-8")
        print(f"[INFO] Pipeline log saved to: {log_path}")

    return log_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all or selected stages of the FFT acoustic emission pipeline."
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default=None,
        help=f"Config path or filename (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "-s",
        "--stages",
        type=int,
        nargs="+",
        default=None,
        help="Specific stage numbers to run in order, e.g. --stages 3 4 or --stages 5 6.",
    )
    parser.add_argument(
        "--from-stage",
        type=int,
        default=1,
        help="Starting stage when --stages is not given (default: 1).",
    )
    parser.add_argument(
        "--to-stage",
        type=int,
        default=6,
        help="Ending stage when --stages is not given (default: 6).",
    )
    args, _ = parser.parse_known_args()
    return args


if __name__ == "__main__":
    cli_args = _parse_args()
    if cli_args.stages is not None:
        stage_list = cli_args.stages
    else:
        if cli_args.from_stage > cli_args.to_stage:
            raise ValueError(
                f"--from-stage ({cli_args.from_stage}) cannot be greater than --to-stage ({cli_args.to_stage})."
            )
        stage_list = list(range(cli_args.from_stage, cli_args.to_stage + 1))

    run_pipeline(config_arg=cli_args.config, stages=stage_list)
