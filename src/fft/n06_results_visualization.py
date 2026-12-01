from itertools import combinations
from pathlib import Path

import pandas as pd
from joblib import load
from mylib import load_config  # type: ignore
from mylib.utils.time_report import Profiler  # type: ignore

from src.fft.pipeline_utils import (
    DEFAULT_CONFIG_PATH,
    get_fft_paths,
    parse_config_args,
)
from utils.force_mts import limit_finder, plot_stress_hits
from utils.unsupervised_functions import (
    plot_cluster_feat,
    plot_cluster_tsne,
)


def main(config_arg: str | Path | None = DEFAULT_CONFIG_PATH) -> None:
    """Stage 6: Generate diagnostic and summary plots for the selected clustering model."""
    timer = Profiler()
    config = load_config(config_arg)
    results_cfg = config.get("results_visualization", {})
    plot_cfg = results_cfg.get("plots", {})
    enabled_plots = results_cfg.get("enabled_plots", {})
    features_to_plot = results_cfg.get("features_to_plot", [])

    show_plots = bool(plot_cfg.get("show", False))
    save_plots = bool(plot_cfg.get("save", True))
    img_format = str(plot_cfg.get("format", "png"))
    use_log_scale = bool(plot_cfg.get("use_log_scale", False))

    paths = get_fft_paths(config, create=True)
    models_dir = paths["models_dir"]
    fig_dir = paths["models_figures_dir"]

    labeled_csv_path = models_dir / "data_labeled.csv"
    if not labeled_csv_path.exists():
        raise FileNotFoundError(
            f"Labeled dataset not found at: {labeled_csv_path}. Run Stage 5 first."
        )

    # Import data
    with timer.section("Load data"):
        data = pd.read_csv(labeled_csv_path)
        if data.empty:
            raise ValueError(f"Labeled dataset is empty at: {labeled_csv_path}")
        test_ids = data["test_id"].unique()

        force_path = paths["force_data_path"]
        force = pd.read_csv(force_path) if force_path.exists() else None

    # 1. Feature vs Feature per test_id
    if enabled_plots.get("feat_vs_feat_test_id", False):
        with timer.section("Feature vs Feature per test_id"):
            print("[INFO] Plotting Feature vs Feature Test ID images...")

            feat_vs_feat_test_id_dir = fig_dir / "feat_vs_feat_test_id"
            feat_vs_feat_test_id_dir.mkdir(parents=True, exist_ok=True)

            for feat_x, feat_y in combinations(features_to_plot, 2):
                for test_id in test_ids:
                    sub_dir = feat_vs_feat_test_id_dir / test_id
                    sub_dir.mkdir(parents=True, exist_ok=True)

                    figure_path = (
                        sub_dir / f"{feat_x}_vs_{feat_y}_test_{test_id}.{img_format}"
                    )
                    plot_data = data[data["test_id"] == test_id]
                    plot_cluster_feat(
                        labels=plot_data["label"],
                        X=plot_data,
                        feat_x=feat_x,
                        feat_y=feat_y,
                        title=f"Test ID {test_id}: {feat_x} vs {feat_y}",
                        figure_path=figure_path,
                        show=show_plots,
                        save=save_plots,
                    )

    # 2. Cumulative hits vs Stress per test_id
    if enabled_plots.get("hits_vs_stress", False) or enabled_plots.get(
        "hits_vs_stress_per_label", False
    ):
        with timer.section("Hits vs Stress"):
            if force is None or force.empty:
                print(
                    f"[WARN] Force data not found at '{force_path}'; skipping hits_vs_stress."
                )
            else:
                print("[INFO] Plotting Cumulative hits vs Stress...")
                stress_base_dir = fig_dir / "hits_vs_stress"
                stress_base_dir.mkdir(parents=True, exist_ok=True)

                limits = (
                    limit_finder(data, force)
                    if plot_cfg.get("use_limit_finder", False)
                    else None
                )
                for test_id in test_ids:
                    sub_dir = (
                        stress_base_dir / str(test_id)
                        if test_id is not None
                        else stress_base_dir
                    )
                    sub_dir.mkdir(parents=True, exist_ok=True)
                    figure_path = (
                        sub_dir / f"hits_vs_stress_test_{test_id}.{img_format}"
                    )
                    
                    if enabled_plots.get("hits_vs_stress", False):
                        plot_stress_hits(
                            data=data,
                            force=force,
                            test_id=test_id,
                            limits=limits,
                            use_log_scale=use_log_scale,
                            figure_path=figure_path,
                            show=show_plots,
                            save=save_plots,
                        )

                    # 3. Cumulative hits vs Stress broken down per cluster label
                    if enabled_plots.get("hits_vs_stress_per_label", False):
                        print("[INFO] Plotting Hits vs Stress per label...")
                        test_data = data[data["test_id"] == test_id]
                        for label in test_data["label"].unique():
                            figure_path = (
                                sub_dir
                                / f"hits_vs_stress_test_{test_id}_label_{label}.{img_format}"
                            )
                            plot_stress_hits(
                                data=test_data[test_data["label"] == label],
                                force=force,
                                test_id=test_id,
                                limits=limits,
                                use_log_scale=use_log_scale,
                                figure_path=figure_path,
                                show=show_plots,
                                save=save_plots,
                            )
    # 4. t-SNE clustering overview
    if enabled_plots.get("tsne_clustering", False):
        with timer.section("t-SNE clustering"):
            print("[INFO] Plotting t-SNE clustering...")
            tsne_path = paths["preprocessed_data_path"]
            if not tsne_path.exists():
                print(
                    f"[WARN] Preprocessed t-SNE data not found at '{tsne_path}'; skipping tsne_clustering."
                )
            else:
                _, X_reduced, _, _, _ = load(tsne_path).values()
                tsne_dir = fig_dir / "tsne_clustering"
                tsne_dir.mkdir(parents=True, exist_ok=True)
                figure_path = tsne_dir / f"t-SNE_Clustering.{img_format}"

                plot_cluster_tsne(
                    labels=data["label"],
                    X_reduced=X_reduced,
                    figure_path=figure_path,
                    show=show_plots,
                    save=save_plots,
                )
    timer.report()


if __name__ == "__main__":
    args = parse_config_args(
        "Stage 6: Visualize selected unsupervised clustering results."
    )
    main(config_arg=args.config)
