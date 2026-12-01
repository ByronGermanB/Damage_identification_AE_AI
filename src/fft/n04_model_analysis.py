from itertools import combinations
from pathlib import Path

import numpy as np
from joblib import load
from mylib import configure_plots, load_config  # type: ignore
from mylib.utils.time_report import Profiler  # type: ignore

from src.fft.pipeline_utils import (
    DEFAULT_CONFIG_PATH,
    get_fft_paths,
    parse_config_args,
)
from utils.unsupervised_functions import (
    normalize_dbscan_results,
    normalize_kmeans_results,
    plot_cluster_feat,
    plot_cluster_tsne,
    plot_dbscan_metrics,
    plot_kmeans_per_k,
)

configure_plots()

def main(config_arg: str | Path | None = DEFAULT_CONFIG_PATH) -> None:
    """Stage 4: Analyze unsupervised clustering grid-search results for a trial."""
    timer = Profiler()
    config = load_config(config_arg)
    analysis_cfg = config.get("trial_analysis", {})
    plots_cfg = analysis_cfg.get("plots", {})
    show_plots = bool(plots_cfg.get("show", False))
    save_plots = bool(plots_cfg.get("save", True))
    img_format = str(plots_cfg.get("format", "png"))

    paths = get_fft_paths(config, create=True)

    # Import datasets
    data_path = paths["dataset_dir"] / "preprocessed_data.joblib"
    X_original, X_reduced, X, _, _ = load(data_path).values()
    print(f'Preprocessed data loaded from: "{data_path}"')

    with timer.section("Load & summarize DBSCAN"):
        dbscan_results_path = paths["trial_results_dir"] / "dbscan_results.joblib"
        if not dbscan_results_path.exists():
            raise FileNotFoundError(
                f"DBSCAN results not found at: {dbscan_results_path}. Run Stage 3 first."
            )

        dbscan_raw = load(dbscan_results_path)
        dbscan_df = normalize_dbscan_results(dbscan_raw)

        dbscan_models_path = paths["trial_results_dir"] / "dbscan_models.joblib"
        dbscan_models = load(dbscan_models_path)

        if dbscan_df.empty:
            print(
                "[WARN] DBSCAN results table is empty; no models matched target_clusters."
            )
        else:
            # Rank candidates by high silhouette, low DBI, and moderate noise (< 40% if available)
            ranked = dbscan_df.copy()
            if "noise_pct" in ranked.columns:
                low_noise = ranked[ranked["noise_pct"] <= 40.0]
                if not low_noise.empty:
                    ranked = low_noise
            sort_cols = [c for c in ["silhouette", "dbi"] if c in ranked.columns]
            ascending = [c == "dbi" for c in sort_cols]
            if sort_cols:
                ranked = ranked.sort_values(by=sort_cols, ascending=ascending)

            print("[INFO] Top DBSCAN candidate model indices:")
            preview_cols = [
                c
                for c in [
                    "model_index",
                    "epsilon",
                    "min_samples",
                    "n_clusters",
                    "noise_pct",
                    "silhouette",
                    "dbi",
                ]
                if c in ranked.columns
            ]
            print(ranked[preview_cols].head(5).to_string(index=False))

    with timer.section("Optional K-means summary"):
        kmeans_results_path = paths["trial_results_dir"] / "kmeans_results.joblib"
        kmeans_models_path = paths["trial_results_dir"] / "kmeans_models.joblib"
        if kmeans_results_path.exists():
            kmeans_df = normalize_kmeans_results(load(kmeans_results_path))
            if not kmeans_df.empty and show_plots and save_plots:
                kmeans_fig_dir = paths["trial_figures_dir"] / "kmeans"
                kmeans_fig_dir.mkdir(parents=True, exist_ok=True)
                kmeans_models = load(kmeans_models_path)

                # plot k-means results
                print("[INFO] Plotting K-means results...")
                print("[INFO] Plotting silhouette scores...")
                plot_kmeans_per_k(
                    X=X,
                    kmeans_per_k=kmeans_models,
                    silhouette_scores=kmeans_df["silhouette"].values,
                    figure_path=kmeans_fig_dir / f"silhouette_scores.{img_format}",
                    save=save_plots,
                    show=show_plots,
                )

                for model in kmeans_models:
                    print(
                        f"[INFO] Plotting K-means cluster in t-SNE for k={model.n_clusters}..."
                    )
                    plot_cluster_tsne(
                        labels=model.labels_,
                        X_reduced=X_reduced,
                        figure_path=kmeans_fig_dir
                        / f"tsne_kmeans_k_{model.n_clusters}.{img_format}",
                        save=save_plots,
                        show=show_plots,
                    )

                    for feature_x, feature_y in combinations(X_original.columns, 2):
                        figure_path = (
                            kmeans_fig_dir
                            / f"k{model.n_clusters}_{feature_x}_vs_{feature_y}.{img_format}"
                        )
                        print(
                            f"[INFO] Plotting K-means cluster {feature_x} and {feature_y}..."
                        )
                        plot_cluster_feat(
                            labels=model.labels_,
                            X=X_original,
                            feat_x=feature_x,
                            feat_y=feature_y,
                            figure_path=figure_path,
                            save=save_plots,
                            show=show_plots,
                        )

    with timer.section("Diagnostic plots"):
        dbscan_fig_dir = paths["trial_figures_dir"] / "dbscan"
        dbscan_fig_dir.mkdir(parents=True, exist_ok=True)
        plot_dbscan_metrics(
            dbscan_df=dbscan_df,
            fig_path=dbscan_fig_dir / f"dbscan_grid_metrics.{img_format}",
            show=show_plots,
            save=save_plots,
        )

        for model in dbscan_models:
            if show_plots and save_plots:
                eps = model.eps
                min_samples = model.min_samples

                k = len(np.unique(model.labels_)) - (1 if -1 in model.labels_ else 0)

                print(
                    f"[INFO] Plotting DBSCAN cluster in t-SNE for eps={eps}, min_samples={min_samples}, k={k}..."
                )
                plot_cluster_tsne(
                    labels=model.labels_,
                    X_reduced=X_reduced,
                    figure_path=dbscan_fig_dir
                    / f"tsne_k_{k}_eps_{eps}_min_samples_{min_samples}.{img_format}",
                    save=save_plots,
                    show=show_plots,
                )

                for feature_x, feature_y in combinations(X_original.columns, 2):
                    print(f"[INFO] Plotting DBSCAN cluster {feature_x} and {feature_y}...")
                    figure_path = (
                        dbscan_fig_dir
                        / f"k{k}_eps_{eps}_min_samples_{min_samples}_{feature_x}_vs_{feature_y}.{img_format}"
                    )
                    plot_cluster_feat(
                        labels=model.labels_,
                        X=X_original,
                        feat_x=feature_x,
                        feat_y=feature_y,
                        figure_path=figure_path,
                        save=save_plots,
                        show=show_plots,
                    )
    timer.report()


if __name__ == "__main__":
    args = parse_config_args(
        "Stage 4: Analyze unsupervised clustering grid-search results."
    )
    main(config_arg=args.config)
