import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump, load
from mylib import (  # type: ignore
    configure_plots,
    load_config,
    resolve_path,
)
from mylib.utils.time_report import Profiler  # type: ignore

from src.fft.pipeline_utils import (
    DEFAULT_CONFIG_PATH,
    get_fft_paths,
    parse_config_args,
)

# Functions for dataset splitting
from utils.fft_analysis import train_test_set

# Functions for DBSCAN model
from utils.unsupervised_functions import (
    grid_search_dbscan,
    kmeans_per_k,
    tsne,
)

configure_plots()


class _OutputTee:
    """Send printed output to both the console and a text buffer."""

    def __init__(self, console, buffer):
        self.console = console
        self.buffer = buffer

    def write(self, text):
        self.console.write(text)
        self.buffer.write(text)

    def flush(self):
        self.console.flush()
        self.buffer.flush()


def main(config_arg: str | Path | None = DEFAULT_CONFIG_PATH) -> None:
    """Stage 3: Normalize selected AE features, run t-SNE, and train clustering models."""
    timer = Profiler()
    original_stdout = sys.stdout
    output_buffer = io.StringIO()
    sys.stdout = _OutputTee(original_stdout, output_buffer)

    config = load_config(config_arg, return_path=False)
    paths = get_fft_paths(config, create=True)

    train_cfg = config.get("training", {})
    dbscan_cfg = train_cfg.get("dbscan", {})
    plot_cfg = train_cfg.get("plots", {})
    show_plots = plot_cfg.get("show", False)
    save_plots = plot_cfg.get("save", True)
    img_format = plot_cfg.get("format", "png")

    # Import datasets
    data_path = train_cfg.get("reuse_saved_data_path")
    if data_path is not None:
        DATA_PATH = resolve_path(data_path)
        X_original, X_reduced, X, y , hits = load(DATA_PATH).values()
        print(f'[INFO] Loaded preprocessed data from: "{data_path}"')

    else:
        data = pd.read_csv(paths["features_path"])
        data = data.head(100)
        normalization_cfg = train_cfg.get("norrmalization", {})

        requested_features = train_cfg.get("features")
        if requested_features:
            missing = [c for c in requested_features if c not in data.columns]
            if missing:
                print(
                    f"[WARN] Requested features not found in DataFrame and skipped: {missing}"
                )

        # Separate features and labels
        X_original, X, y, hits = train_test_set(
            data,
            normalization=normalization_cfg.get("type", "log-std"),
            columns_to_transform=normalization_cfg.get(
                "columns_to_transform", ["energy"]
            ),
            features=requested_features,
            split=False,
        )

        if train_cfg.get("use_tsne", False):
            with timer.section("TSNE"):
                # T-SNE
                print("[INFO] Computing t-SNE embedding...")
                X_reduced = tsne(
                    X,
                    paths["trial_figures_dir"] / f"t-SNE Visualization.{img_format}",
                    show=show_plots,
                    save=save_plots,
                )
        else:
            X_reduced = X

    if train_cfg.get("save_data", False):
        data_saving_path = paths["dataset_dir"] / "preprocessed_data.joblib"

        dump(
            {
                "X_original": X_original,
                "X_reduced": X_reduced,
                "X": X,
                "y": y,
                "hits": hits,
            },
            data_saving_path,
        )
        print(f'Preprocessed data saved at: "{data_saving_path}"')

    # =============================================================================
    # K-means by k
    # =============================================================================
    kmeans_models = None
    kmeans_results = None
    k_max = int(dbscan_cfg.get("k_max", 6))

    if train_cfg.get("use_kmeans", False):
        with timer.section("K-means"):
            print("[INFO] Performing K-means clustering...")
            kmeans_models, silhouette_scores, dbi_kmeans = kmeans_per_k(
                X_reduced, k_max
            )
            kmeans_results = {
                "silhouette_scores": silhouette_scores,
                "dbi_kmeans": dbi_kmeans,
            }

    # =============================================================================
    # DBSCAN
    # =============================================================================
    with timer.section("DBSCAN"):
        # Parameters for DBSCAN
        epsilon_values = dbscan_cfg.get("epsilon_values", [0.5, 1.0, 1.5, 2.0])

        min_samples_limits = dbscan_cfg.get("min_samples_limits", [5, 50])
        min_samples_num = int(dbscan_cfg.get("min_samples_num", 10))

        min_samples_values = np.linspace(
            min_samples_limits[0], min_samples_limits[1], min_samples_num, dtype=int
        )

        target_clusters = list(range(2, k_max + 1))
        dbscan_models, results = grid_search_dbscan(
            X_reduced, target_clusters, epsilon_values, min_samples_values
        )

    with timer.section("Saving results"):
        # Save the DBSCAN models and results
        dbscan_models_path = paths["trial_results_dir"] / "dbscan_models.joblib"
        dbscan_results_path = paths["trial_results_dir"] / "dbscan_results.joblib"
        dump(dbscan_models, dbscan_models_path)
        dump(results, dbscan_results_path)
        print(f'DBSCAN models saved at: "{dbscan_models_path}"')
        print(f'DBSCAN results saved at: "{dbscan_results_path}"')

        # Save the K-means models and results if used
        if kmeans_models is not None and kmeans_results is not None:
            kmeans_models_path = paths["trial_results_dir"] / "kmeans_models.joblib"
            kmeans_results_path = paths["trial_results_dir"] / "kmeans_results.joblib"
            dump(kmeans_models, kmeans_models_path)
            dump(kmeans_results, kmeans_results_path)
            print(f'K-means models saved at: "{kmeans_models_path}"')
            print(f'K-means results saved at: "{kmeans_results_path}"')

        # Save everything printed during the run while keeping console output.
        sys.stdout = original_stdout
        report_path = paths["trial_results_dir"] / "training_output.txt"
        report_path.write_text(output_buffer.getvalue(), encoding="utf-8")
        print(f'[INFO] Training log saved at: "{report_path}"')

    timer.report()


if __name__ == "__main__":
    args = parse_config_args("Stage 3: Train unsupervised clustering models.")
    main(config_arg=args.config)
