import shutil
from pathlib import Path
from typing import Any

import pandas as pd
from joblib import dump, load
from mylib import load_config  # type: ignore
from mylib.utils.time_report import Profiler  # type: ignore

from src.fft.pipeline_utils import (
    DEFAULT_CONFIG_PATH,
    get_fft_paths,
    parse_config_args,
)


def _format_results_summary(
    metadata: dict[str, Any],
    selected_results: Any,
) -> str:
    """Format model metadata and selected evaluation metrics into readable text."""
    lines = [f"{key}: {value}" for key, value in metadata.items()]
    lines.append("---")

    if isinstance(selected_results, dict):
        for key, value in selected_results.items():
            lines.append(f"{key}: {value}")
    else:
        lines.append(f"results: {selected_results}")

    return "\n".join(lines) + "\n"


def main(config_arg: str | Path | None = DEFAULT_CONFIG_PATH) -> None:
    """Stage 5: Select and export a clustering model and save labeled AE data."""

    timer = Profiler()
    config = load_config(config_arg)
    sel_cfg = config.get("model_selection", {})

    dataset_name = config["dataset_name"]
    trial_name = config["trial_name"]
    model_type = sel_cfg.get("model_type", "dbscan")
    output_model_name = sel_cfg.get("output_model_name", f"{model_type}_selected")
    index = int(sel_cfg.get("index", 0))

    paths = get_fft_paths(config, create=True)
    trials_dir = paths["trial_results_dir"]
    models_dir = paths["models_dir"]

    with timer.section("Load trial artifacts"):
        models_path = trials_dir / f"{model_type}_models.joblib"
        results_path = trials_dir / f"{model_type}_results.joblib"

        if not models_path.exists():
            raise FileNotFoundError(f"Models file not found: {models_path}")
        if not results_path.exists():
            raise FileNotFoundError(f"Results file not found: {results_path}")

        models = load(models_path)
        results = load(results_path)

        if not isinstance(models, (list, tuple)) or len(models) == 0:
            raise ValueError(f"No models available in: {models_path}")
        if index < 0 or index >= len(models):
            raise IndexError(
                f"Model index {index} out of range for {len(models)} models in {models_path}."
            )

        selected_model = models[index]
        selected_results = results[index]

    with timer.section("Label dataset"):
        data_path = paths["features_path"]
        if not data_path.exists():
            raise FileNotFoundError(
                f"Feature dataset not found at: {data_path}. Run Stage 1 first."
            )

        data = pd.read_csv(data_path)
        data["label"] = selected_model.labels_
        data["cumulative_label"] = data.groupby("label").cumcount() + 1
        
        labeled_csv_path = models_dir / "data_labeled.csv"
        data.to_csv(labeled_csv_path, index=False)
        print(f'[INFO] Labeled dataset saved to: "{labeled_csv_path}"')

    with timer.section("Save preprocessed data"):
        preprocessed_data_path = paths["preprocessed_data_path"]
        copied_preprocessed_data_path = models_dir / preprocessed_data_path.name
        shutil.copy2(preprocessed_data_path, copied_preprocessed_data_path)
        print(
            f'[INFO] Preprocessed data copied to: "{copied_preprocessed_data_path}"'
        )

    with timer.section("Save selected model"):
        selected_model_path = models_dir / f"{output_model_name}.joblib"
        selected_results_path = models_dir / f"{output_model_name}_results.joblib"
        selected_results_txt_path = models_dir / f"{output_model_name}_results.txt"

        dump(selected_model, selected_model_path)
        dump(selected_results, selected_results_path)

        summary_text = _format_results_summary(
            metadata={
                "dataset_name": dataset_name,
                "trial_name": trial_name,
                "model_type": model_type,
                "output_model_name": output_model_name,
                "selected_index": index,
            },
            selected_results=selected_results,
        )
        selected_results_txt_path.write_text(summary_text, encoding="utf-8")

        print(f'[INFO] Selected model saved to: "{selected_model_path}"')
        print(f'[INFO] Selected results saved to: "{selected_results_path}"')
        print(
            f'[INFO] Selected results summary saved to: "{selected_results_txt_path}"'
        )

    timer.report()


if __name__ == "__main__":
    args = parse_config_args("Stage 5: Select and export the best unsupervised model.")
    main(config_arg=args.config)
