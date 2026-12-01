import os
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FixedFormatter, FixedLocator
from mylib import (  # type: ignore
    IMG_SIZE,
    MARKER_LIST,
    configure_plots,
    get_active_palette,
    img_size_inches,
    resolve_save_target,
    save_fig,
)
from sklearn.cluster import DBSCAN, KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import davies_bouldin_score, silhouette_samples, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler

from utils.feature_selection import get_candidate_features

HITS_COLS = [
    "test_id",
    "trai",
    "sub_trai",
    "hit_id",
    "label",
    "time",
    "amplitude",
    "energy",
    "time_norm",
    "counts",
]


# Class for cluster plots
@dataclass
class ClusterPlotData:
    data: pd.DataFrame
    valid_points: pd.DataFrame
    anomalies: pd.DataFrame
    cluster_order: list[Any]
    palette: list[Any]
    markers: dict[Any, str]


# =============================================================================
# DBSCAN
# =============================================================================
def grid_search_dbscan(X, target_clusters, epsilon_values, min_samples_values):
    """
    Parameters
    ----------
    X : DataFrame, array
        Feature set for training.
    target_clusters : list
        Target number of clusters.
    epsilon_values : array or list
        Values that epsilon can take for clustering.
    min_samples_values : array or list
        Values that min_samples can take for clustering.

    Returns
    -------
    best_models : list
        List containing the DBSCAN models that meet the target clusters condition.
    results : list
        List containing the values of epsilon, min_samples, number of clusters,
        number and percentage of anomalies for each DBSCAN model.

    """
    best_models = []
    results = []

    total_samples = len(X)

    for epsilon in epsilon_values:
        for min_samples in min_samples_values:
            # Create a DBSCAN model with current parameter values
            dbscan_model = DBSCAN(eps=epsilon, min_samples=min_samples)

            # Fit the model and obtain labels
            labels = dbscan_model.fit_predict(X)

            # Check if the number of clusters matches the target_clusters
            unique_labels = np.unique(labels)

            if -1 in unique_labels:
                num_clusters = (
                    len(unique_labels) - 1
                )  # Subtract 1 for the noise cluster
            else:
                num_clusters = len(unique_labels)

            # Check if the current model meets the target_clusters
            if num_clusters in target_clusters:
                # if num_clusters > 1:
                results.append(
                    {
                        "Epsilon": epsilon,
                        "min_samples": min_samples,
                        "Number of Clusters": num_clusters,
                        "Number of Anomalies": np.sum(labels == -1),
                        "Percentage of Anomalies": (
                            np.sum(labels == -1) / total_samples
                        )
                        * 100,
                        "Labels Distribution": {
                            int(label): int(np.sum(labels == label))
                            for label in np.unique(labels)
                            if label != -1
                        },
                        "Silhouette Score": silhouette_score(X, labels),
                        "DBI Score": davies_bouldin_score(X, labels),
                    }
                )
                best_models.append(dbscan_model)
            else:
                print(
                    f"Model with eps={epsilon}, min_samples={min_samples} does not meet the target clusters condition."
                    f"Found {num_clusters} clusters instead of {target_clusters}."
                )

    # Print the results
    print(
        f"\nDBSCAN models that meet the target clusters condition ({target_clusters} clusters):\n"
    )
    for i, result in enumerate(results):
        for key, value in result.items():
            if key == "Labels Distribution":
                print(f"{key}:")
                for label, count in value.items():
                    print(f"    {label}: {count}")
            else:
                print(f"{key}: {value}")
        print(f"Index: {i}")
        print("-----")

    return best_models, results


def kmeans_per_k(X, k, selected_features=None):
    """
    Parameters
    ----------
    X : DataFrame, array
        Feature set for training.
    k : int
        Maximum number of clusters to evaluate.
    selected_features : list, optional
        Names of the features to train the model. The default is None.

    Returns
    -------
    kmeans_per_k : List
        List containing the k-means models trained from 2 to k.
    silhouette_scores : List
        Silhouette score values for each model.
    dbi_scores : List
        Davies-Bouldin score values for each model.

    """
    # Feature selection
    if selected_features is not None:
        X = X[selected_features]

    kmeans_per_k = [
        KMeans(n_clusters=i, random_state=42).fit(X) for i in range(2, k + 1)
    ]

    # Calculate scores for each k
    silhouette_scores = [silhouette_score(X, model.labels_) for model in kmeans_per_k]

    dbi_scores = [davies_bouldin_score(X, model.labels_) for model in kmeans_per_k]

    # Print silhouette scores for each model
    for i, score in enumerate(silhouette_scores, start=2):
        print(f"Model index: {i - 2}, k={i}, Silhouette Score: {score:.4f}")

    for i, score in enumerate(dbi_scores, start=2):
        print(f"Model index: {i - 2}, k={i}, Davies-Bouldin Score: {score:.2f}")

    return kmeans_per_k, silhouette_scores, dbi_scores


def prepare_cluster_plot_data(
    X: pd.DataFrame | np.ndarray,
    labels: np.ndarray | pd.Series | list[Any],
    *,
    columns: list[str] | None = None,
    marker_list: list[str] = MARKER_LIST,
) -> ClusterPlotData:
    """
    Combine features `X` and cluster `labels` into a single aligned DataFrame,
    split valid cluster points from noise/anomalies (`noise_label`), and build
    consistent `cluster_order`, `palette`, and `markers` mappings.
    """
    noise_label = -1
    if isinstance(X, pd.DataFrame):
        X_df = X.drop(columns=["Labels"], errors="ignore").copy()
        labels_series = pd.Series(labels, name="Labels", index=X_df.index)
    else:
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if columns is not None and len(columns) == X.shape[1]:
            col_names = list(columns)
        else:
            col_names = [f"feat_{idx}" for idx in range(X.shape[1])]
        X_df = pd.DataFrame(X, columns=col_names)
        labels_series = pd.Series(labels, name="Labels", index=X_df.index)

    data = pd.concat([X_df, labels_series], axis=1)
    valid_points = data[data["Labels"] != noise_label]
    anomalies = data[data["Labels"] == noise_label]

    cluster_order = list(pd.unique(valid_points["Labels"]))
    palette = get_active_palette(len(cluster_order))
    markers = {
        lbl: marker_list[idx % len(marker_list)]
        for idx, lbl in enumerate(cluster_order)
    }

    return ClusterPlotData(
        data=data,
        valid_points=valid_points,
        anomalies=anomalies,
        cluster_order=cluster_order,
        palette=palette,
        markers=markers,
    )


def tsne(
    X: pd.DataFrame | np.ndarray,
    figure_path: str | Path = "t-SNE Visualization.pdf",
    figsize: tuple[float, float] = IMG_SIZE,
    title: str = "t-SNE Visualization",
    show_title: bool = True,
    selected_features: list[str] | None = None,
    save: bool = False,
    show: bool = False,
):
    """
    Parameters
    ----------
    X : DataFrame, array
        Feature set for training.
    figure_path : str
        Directory to save the figure.
    selected_features : list, optional
        Names of the features to train the model. The default is None.
    save : boolean, optional
        "True" to save the image. The default is False.

        e.g. t-SNE Visualization.pdf
    Returns
    -------
    X_reduced : Array
        Array with 2 columns containing the dimensionality reduction for clustering training.

    Plots and (saves) a scatter plot of the data with dimensionality reduction in PDF format.

    """
    print("Running t-SNE...")
    # Feature selection (if backward elimination was used)
    if selected_features is not None:
        X = X[selected_features]

    tsne = TSNE(n_components=2, init="random", learning_rate="auto", random_state=42)
    X_reduced = tsne.fit_transform(X)

    # Create a DataFrame for easy use with Seaborn
    tsne_df = pd.DataFrame(X_reduced, columns=[f"t-SNE_{i + 1}" for i in range(2)])

    # Create a scatter plot with Seaborn
    fig, ax = plt.subplots(figsize=img_size_inches(figsize))
    sns.scatterplot(
        data=tsne_df,
        x="t-SNE_1",
        y="t-SNE_2",
        ax=ax,
    )

    if show_title and title:
        ax.set_title(title)
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.grid(True)
    ax.set_axisbelow(True)

    # Save the image in figure_path
    if save:
        save_fig(fig, figure_path)
    if show:
        plt.show()
    plt.close(fig)

    return X_reduced


def train_test_set(
    data: pd.DataFrame,
    normalization: str | None = None,
    columns_to_transform: list[str] | None = None,
    features: list[str] | None = None,
    split: bool = True,
    test_size: float = 0.2,
):
    if features:
        missing = [c for c in features if c not in data.columns]
        if missing:
            raise KeyError(f"Requested features not found in DataFrame: {missing}")

    feature_cols = get_candidate_features(data, include=features)
    # Guard against accidentally passing metadata/non-feature columns in `features`
    # feature_cols = [c for c in feature_cols if c not in META_OR_NON_FEATURE_COLS]
    if not feature_cols:
        raise ValueError("No valid numeric non-constant feature columns found.")

    X = data[feature_cols].copy()
    y = (
        data["label"].copy()
        if "label" in data.columns
        else pd.Series(0, index=data.index, name="label")
    )
    X_original = X.copy()

    target_cols = (
        list(X.columns)
        if columns_to_transform is None
        else [c for c in columns_to_transform if c in X.columns]
    )

    if normalization in {"log", "log-std"} and target_cols:
        for col in target_cols:
            if (pd.to_numeric(X[col], errors="coerce") <= 0).any():
                raise ValueError(
                    f"Cannot apply np.log to non-positive values in column '{col}'."
                )
        log_transformer = FunctionTransformer(np.log)
        X[target_cols] = log_transformer.transform(X[target_cols])

    if normalization == "std" and target_cols:
        X[target_cols] = StandardScaler().fit_transform(X[target_cols])
    elif normalization == "min_max" and target_cols:
        X[target_cols] = MinMaxScaler().fit_transform(X[target_cols])
    elif normalization == "log-std":
        scaled = StandardScaler().fit_transform(X)
        X = pd.DataFrame(scaled, columns=X.columns, index=X.index)

    if split:
        stratify_target = y if y.nunique(dropna=True) > 1 else None
        return train_test_split(
            X,
            y,
            test_size=test_size,
            stratify=stratify_target,
            random_state=0,
            shuffle=True,
        )

    available_hits_cols = [c for c in HITS_COLS if c in data.columns]
    hits = data[available_hits_cols].copy()
    hits["Count"] = 1
    return X_original, X, y, hits


def plot_kmeans_per_k(
    X: pd.DataFrame | np.ndarray,
    kmeans_per_k: list[Any],
    silhouette_scores: list[float] | np.ndarray,
    figure_path: str | Path = "Silhouette Analysis for K-Means Clustering.pdf",
    figsize: tuple[float, float] = (180.0, 140.0),
    show_title: bool = True,
    save: bool = False,
    show: bool = False,
) -> plt.Figure:
    """
    Parameters
    ----------
    X : DataFrame, array
        Feature set for training.
    kmeans_per_k : List
        List of k-means models.
    silhouette_scores : List
        Silhouette score values for each model.
    figure_path : str
        Directory to save the figure.
    save : boolean, optional
        "True" to save the image. The default is False.

        e.g. Silhouette Analysis for K-Means Clustering.pdf
    Returns
    -------
    Plot per-cluster silhouette coefficient profiles across candidate K-means models.
    `figsize` is specified in millimeters `(width, height)`.
    """

    n_plots = len(kmeans_per_k)
    if n_plots == 0:
        raise ValueError("kmeans_per_k must contain at least one model.")

    scores_list = list(silhouette_scores)
    if len(scores_list) < n_plots:
        raise ValueError(
            "silhouette_scores must have at least as many entries as kmeans_per_k."
        )

    ncols = min(3, int(np.ceil(np.sqrt(n_plots))))
    nrows = int(np.ceil(n_plots / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=img_size_inches(figsize),
        squeeze=False,
        constrained_layout=True,
    )
    axes = axes.ravel()

    # Add a super title
    if show_title:
        fig.suptitle("Silhouette Analysis for K-Means Clustering")

    padding = max(1, len(X) // 30)

    for plot_index, (model, score) in enumerate(zip(kmeans_per_k, scores_list)):
        ax = axes[plot_index]
        labels = np.asarray(model.labels_)
        cluster_labels = np.unique(labels)
        n_clusters = len(cluster_labels)

        silhouette_coefficients = silhouette_samples(X, labels)

        pos = padding
        ticks = []
        tick_labels = []

        for cluster_label in cluster_labels:
            coeffs = silhouette_coefficients[labels == cluster_label]
            coeffs = np.sort(coeffs)

            color = plt.cm.nipy_spectral(float(len(ticks)) / max(1, n_clusters))
            y_positions = np.arange(pos, pos + len(coeffs))
            ax.fill_betweenx(
                y_positions,
                0,
                coeffs,
                facecolor=color,
                edgecolor=color,
                alpha=0.7,
            )
            ticks.append(pos + len(coeffs) // 2)
            tick_labels.append(str(cluster_label))
            pos += len(coeffs) + padding

        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FixedFormatter(tick_labels))
        ax.set_xticks([-0.1, 0, 0.2, 0.4, 0.6, 0.8, 1])

        row, col = divmod(plot_index, ncols)
        if col == 0:
            ax.set_ylabel("Cluster")

        if row == nrows - 1:
            ax.set_xlabel("Silhouette Coefficient")

        ax.axvline(x=score, color="red", linestyle="--")
        ax.set_title(f"$k={n_clusters}$")
        # Activate grid
        ax.grid(axis="x", linestyle="--", which="major", color="grey", alpha=0.5)
        ax.set_axisbelow(True)  # Set grid lines behind the data points

    for ax in axes[n_plots:]:
        ax.remove()

    if save:
        save_fig(fig, figure_path)
    if show:
        plt.show()
    plt.close(fig)

    return fig


def plot_silhouette(
    labels, X, silhouette_score, figure_path, width=90, height=60, save=False
):
    """
    Parameters
    ----------
    labels : array
        Labels of the clusters obtained by k-means or dbscan.
    X : DataFrame, array
        Feature set for training.
    silhouette_score : List
        Silhouette score values for each model.
    figure_path : str
        Directory to save the figure.
    width : int or float, optional
        Width of the figure in millimeters. The default is 90

    height : int or float, optional
        Height of the figure in millimeters. The default is 60
    save : boolean, optional
        "True" to save the image. The default is False.

        e.g. Silhouette Analysis for K-Means Clustering.pdf
    Returns
    -------
    Plots and (saves) the silhouette score graphs in PDF format.

    """

    figsize_inches = (width / 25.4, height / 25.4)
    plt.figure(figsize=figsize_inches, tight_layout=True)

    unique_labels = np.unique(labels)
    k = unique_labels.size

    silhouette_coefficients = silhouette_samples(X, labels)

    padding = len(X) // 30
    pos = padding
    ticks = []
    for i in range(k):
        coeffs = silhouette_coefficients[labels == i]
        coeffs.sort()

        color = plt.cm.nipy_spectral(float(i) / k)
        plt.fill_betweenx(
            np.arange(pos, pos + len(coeffs)),
            0,
            coeffs,
            facecolor=color,
            edgecolor=color,
            alpha=0.7,
        )
        ticks.append(pos + len(coeffs) // 2)
        pos += len(coeffs) + padding

    plt.gca().yaxis.set_major_locator(FixedLocator(ticks))
    plt.gca().yaxis.set_major_formatter(FixedFormatter(range(k)))
    plt.gca().set_xticks([-0.1, 0, 0.2, 0.4, 0.6, 0.8, 1])

    plt.ylabel("Cluster")
    plt.xlabel("Silhouette Coefficient")

    plt.axvline(x=silhouette_score, color="red", linestyle="--")
    plt.title("Silhouette Analysis")
    # Activate grid
    plt.grid(axis="x", linestyle="--", which="major", color="grey", alpha=0.5)
    plt.gca().set_axisbelow(True)  # Set grid lines behind the data points

    # Save the image in figure_path
    if save:
        figure_filename = "Silhouette Analysis.pdf"
        figure_path_name = os.path.join(figure_path, figure_filename)
        plt.savefig(figure_path_name, format="pdf", bbox_inches="tight")

    plt.show()


def tsne_3d(X, figure_path, width=180, height=120, selected_features=None, save=False):
    """
    Parameters
    ----------
    X : DataFrame, array
        Feature set for training.
    figure_path : str
        Directory to save the figure.
    width : int or float, optional
        Width of the figure in millimeters. The default is 90
    height : int or float, optional
        Height of the figure in millimeters. The default is 60
    selected_features : list, optional
        Names of the features to train the model. The default is None.
    save : boolean, optional
        "True" to save the image. The default is False.

        e.g. t-SNE 3D Visualization.pdf
    Returns
    -------
    X_reduced : Array
        Array with 3 columns containing the dimensionality reduction for clustering training.

    Plots and (saves) a scatter plot of the data with dimensionality reduction in PDF format.

    """
    print("Running t-SNE in 3D...")
    # Feature selection (if backward elimination was used)
    if selected_features is not None:
        X = X[selected_features]

    tsne = TSNE(n_components=3, init="random", learning_rate="auto", random_state=42)
    X_reduced = tsne.fit_transform(X)

    # Create a DataFrame for easy use with Seaborn
    tsne_df = pd.DataFrame(X_reduced, columns=[f"t-SNE_{i + 1}" for i in range(3)])

    # Create a 3D scatter plot
    figsize_inches = (width / 25.4, height / 25.4)
    fig = plt.figure(figsize=figsize_inches, tight_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(
        tsne_df["t-SNE_1"],
        tsne_df["t-SNE_2"],
        tsne_df["t-SNE_3"],
        c=tsne_df.index,
        cmap="viridis",
    )
    ax.set_title("t-SNE 3D Visualization")
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.set_zlabel("t-SNE Dimension 3")
    fig.colorbar(scatter, ax=ax, shrink=0.5, aspect=5)

    # Save the image in figure_path
    if save:
        figure_filename = "t-SNE 3D Visualization.pdf"
        figure_path_name = os.path.join(figure_path, figure_filename)
        plt.savefig(figure_path_name, format="pdf", bbox_inches="tight")

    plt.show()

    return X_reduced


def plot_cluster_feat(
    labels: np.ndarray | pd.Series | list[Any],
    X: pd.DataFrame | np.ndarray,
    feat_x: str | int,
    feat_y: str | int,
    figure_path: str | Path = "Feat_vs_Feat_clustering.pdf",
    title: str | None = None,
    subtitle: str | None = None,
    show_title: bool = True,
    x_label: str | None = None,
    y_label: str | None = None,
    figsize: tuple[float, float] = IMG_SIZE,
    ax: plt.Axes | None = None,
    i: int = 1,
    n_col: int = 1,
    save: bool = False,
    show: bool = False,
) -> plt.Axes:
    """
    Parameters
    ----------
    labels : array
        Labels of the clusters obtained by k-means or dbscan.
    X : DataFrame, array
        Feature set for training.
    feat_x : str
        Name of feature 1 to plot.
    feat_y : str
        Name of feature 2 to plot.
    figure_path : str
        Directory to save the figure.
    title : str or list, optional
        Title of the figure. If left as default, it will be {feat_1} vs {feat_2} -
        Clustering. The default is None
    subtitle : str or list, optional
        Subtitle of the figure. If left as default, it will be {feat_1} vs {feat_2} -
        Clustering. The default is None
    x_label : str, optional
        Label for the x-axis. The default is None
    y_label : str, optional
        Label for the y-axis. The default is None
    width : int or float, optional
        Width of the figure in millimeters. The default is 90
    height : int or float, optional
        Height of the figure in millimeters. The default is 60
    ax : axes, optional
        Axes subplot. The default is None.
    i : int, optional
        Counter for plotting each subplot. The default is 1.
    n_col : int, optional
        Number of columns. The default is 1.
    n_row : int, optional
        Number of rows. The default is 1.
    save : boolean, optional
        "True" to save the image. The default is False.

        e.g. Feat_vs_Feat_{feat_1}_{feat_2} - Clustering.pdf
    Returns
    -------
    Plots and (saves) a scatter plot of two features with labels and markers in PDF format.

    """
    plot_data = prepare_cluster_plot_data(X, labels)
    valid_points = plot_data.valid_points
    anomalies = plot_data.anomalies

    # Create a figure
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=img_size_inches(figsize))
        if show_title:
            ax.set_title(
                f"{feat_x} vs {feat_y} - Clustering" if title is None else title
            )
        ax.set_xlabel(str(feat_x) if x_label is None else x_label)
    else:
        fig = ax.get_figure()
        panel_idx = max(0, i - 1)
        letter = string.ascii_lowercase[panel_idx % len(string.ascii_lowercase)]
        base_xlabel = str(feat_x) if x_label is None else x_label
        ax.set_xlabel(f"{base_xlabel}\n({letter})")
        if show_title:
            ax.set_title(f"{feat_x} vs {feat_y}" if subtitle is None else subtitle)

    if not valid_points.empty:
        sns.scatterplot(
            data=valid_points,
            x=feat_x,
            y=feat_y,
            hue="Labels",
            style="Labels",
            hue_order=plot_data.cluster_order,
            style_order=plot_data.cluster_order,
            palette=plot_data.palette,
            markers=plot_data.markers,
            ax=ax,
        )

    if not anomalies.empty:
        sns.scatterplot(
            data=anomalies,
            x=feat_x,
            y=feat_y,
            color="r",
            marker="x",
            linewidth=1.5,
            label="-1 (Noise)",
            ax=ax,
        )

    # Set y-axis label only for the first plot of each row
    if (i - 1) % max(n_col, 1) == 0:
        ax.set_ylabel(str(feat_y) if y_label is None else y_label)
    else:
        ax.set_ylabel("")

    # Logarithmic scale if you choose energy
    if feat_x == "energy":
        ax.set_xscale("log")

    if feat_y == "energy":
        ax.set_yscale("log")

    # Activate the grid
    ax.grid()
    ax.set_axisbelow(True)  # Set grid lines behind the data points

    if save:
        save_fig(fig, figure_path)
    if show:
        plt.show()
    if own_fig:
        plt.close(fig)

    return ax


def plot_cluster_time(
    labels, hits, test_id, figure_path, width=90, height=60, save=False
):
    """
    Parameters
    ----------
    labels : array
        Labels of the clusters obtaied by k-means or dbscan.
    hits : DataFrame
        DataFrame containing the features over time of the hits and their id.
    test_id : str
        Id of the test to be plotted.
    figure_path : str
        Directory to save the figure.
    width : int or float, optional
        Width of the figure in millimeters. The default is 90
    height : int or float, optional
        Height of the figure in millimeters. The default is 60
    save : boolean, optional
        "True" to save the image. The default is False.

        e.g. Cluster vs Time - {test_id}.pdf

    Returns
    -------
    Plots and (saves) a scatter plot of cluster labels vs time in PDF format.

    """
    # Create a DataFrame with the labels
    labels_df = pd.Series(labels, name="Labels")
    labels_df.index = hits.index

    # Concatenate the new DataFrame with the existing one
    hits_labels = pd.concat([hits, labels_df], axis=1)

    # Condition to filter rows based on the string column
    condition = hits_labels["test_id"] == test_id

    # Filtered DataFrame
    filtered_hits = hits_labels[condition]

    # Define custom markers for each class
    markers = ["o", "s", "^", "v", "D", "p"]  # Customize the markers as desired

    # Plotting with Seaborn scatter plot
    figsize_inches = (width / 25.4, height / 25.4)
    plt.figure(figsize=figsize_inches, tight_layout=True)
    sns.scatterplot(
        x="time",
        y="Labels",
        hue="Labels",
        style="Labels",
        data=filtered_hits,
        markers=markers,
        palette=sns.color_palette(),
        s=100,
    )
    plt.xlabel("Time [s]")
    plt.ylabel("Labels")
    plt.title(f"Cluster vs Time - {test_id}")
    plt.grid()
    plt.grid(axis="y", linestyle="--", which="major", color="grey", alpha=0.5)
    plt.gca().set_axisbelow(True)  # Set grid lines behind the data points

    # Set y-axis ticks to display only integer values
    plt.yticks(
        range(
            int(filtered_hits["Labels"].min()), int(filtered_hits["Labels"].max()) + 1
        )
    )

    # Save the image in figure_path
    if save:
        figure_filename = f"Cluster vs Time - {test_id}.pdf"
        figure_path_name = os.path.join(figure_path, figure_filename)
        plt.savefig(figure_path_name, format="pdf", bbox_inches="tight")

    plt.show()


def plot_cluster_hits(
    labels,
    hits,
    test_id,
    figure_path,
    width=90,
    height=60,
    plot_type="scatter",
    x="time",
    y="Cumulative_Label",
    x_label="Time [s]",
    y_label="Cumulative hits",
    title="Cumulative hits vs Time",
    save=False,
):
    """
    Parameters
    ----------
    labels : array
        Labels of the clusters obtained by k-means or dbscan.
    hits : DataFrame
        DataFrame containing the features over time of the hits and their id.
    test_id : str
        Id of the test to be plotted.
    figure_path : str
        Directory to save the figure.
    width : int or float, optional
        Width of the figure in millimeters. The default is 90
    height : int or float, optional
        Height of the figure in millimeters. The default is 60
    plot_type : str, optional
        Type of plot to create ('scatter' or 'line'). The default is 'scatter'.
    x : str, optional
        Feature over time for the x-axis. The default is 'time'.

        Other options: 'Cumulative_Label', 'Cumulative', 'amplitude', 'energy'
    y : str, optional
        Feature over time for the y-axis. The default is 'Cumulative_Label'.

        Other options: 'time', 'Cumulative', 'amplitude', 'energy'
    x_label : str, optional
        Label for the x-axis. The default is 'Time [s]'.
    y_label : str, optional
        Label for the y-axis. The default is 'Cumulative hits'.
    title : str, optional
        Title of the image to display and save. The default is 'Cumulative hits vs Time'.
    save : boolean, optional
        "True" to save the image. The default is False.

        e.g. Cluster vs Time {test_id}.pdf

    Returns
    -------
    Plots and (saves) a scatter plot of temporal features with labels and markers in PDF format.

    """

    # Create a DataFrame with the labels
    labels_df = pd.Series(labels, name="Labels")
    labels_df.index = hits.index

    # Concatenate the new DataFrame with the existing one
    hits_labels = pd.concat([hits, labels_df], axis=1)

    # Condition to filter rows based on the string column
    condition = hits_labels["test_id"] == test_id

    # Filtered DataFrame
    filtered_hits = hits_labels[condition]
    filtered_hits["Cumulative_Label"] = filtered_hits.groupby("Labels")[
        "Count"
    ].cumsum()

    # Define custom markers for each class
    markers = ["o", "s", "^", "v", "D", "p"]  # Customize the markers as desired

    # Plotting with Seaborn scatter plot or line plot based on plot_type
    figsize_inches = (width / 25.4, height / 25.4)
    plt.figure(figsize=figsize_inches, tight_layout=True)
    if plot_type == "scatter":
        sns.scatterplot(
            x=x,
            y=y,
            hue="Labels",
            style="Labels",
            data=filtered_hits,
            markers=markers,
            palette=sns.color_palette(),
        )
    elif plot_type == "line":
        sns.lineplot(
            x=x,
            y=y,
            hue="Labels",
            style="Labels",
            data=filtered_hits,
            palette=sns.color_palette(),
        )

    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(f"{title} - {test_id}")
    plt.grid()
    plt.gca().set_axisbelow(True)  # Set grid lines behind the data points

    # Save the image in figure_path
    if save:
        figure_filename = f"{title} - {test_id}.pdf"
        figure_path_name = os.path.join(figure_path, figure_filename)
        plt.savefig(figure_path_name, format="pdf", bbox_inches="tight")

    plt.show()


def plot_cluster_tsne(
    labels: np.ndarray | pd.Series | list[Any],
    X_reduced: np.ndarray | pd.DataFrame,
    figure_path: str | Path = "t-SNE Clustering.pdf",
    title: str = "t-SNE Clustering",
    subtitle: str = "",
    show_title: bool = True,
    x_label: str = "t-SNE Dimension 1",
    y_label: str = "t-SNE Dimension 2",
    figsize: tuple[float, float] = IMG_SIZE,
    ax: plt.Axes | None = None,
    i: int = 1,
    n_col: int = 1,
    save: bool = False,
    show: bool = False,
) -> plt.Axes:
    """
    Parameters
    ----------
    labels : array
        Labels of the clusters obtained by k-means or dbscan.
    X_reduced : array
        Dimensionality reduction set obtained with t-SNE and used for clustering training.
    figure_path : str
        Directory to save the figure.
    title : str, optional
        Title of the image to display and save. The default is 't-SNE Clustering'.
    x_label : str, optional
        Label for the x-axis. The default is 't-SNE Dimension 1'.
    y_label : str, optional
        Label for the y-axis. The default is 't-SNE Dimension 2'.
    subtitle : str or list, optional
        Subtitle for each of the subplots. The default is ''.
    width : int or float, optional
        Width of the figure in millimeters. The default is 90
    height : int or float, optional
        Height of the figure in millimeters. The default is 60
    ax : matplotlib axis object, optional
        Axis to plot on. If not provided, a new axis will be created.
    i : int, optional
        Index for subplot. Default is 1.
    n_col : int, optional
        Number of columns. The default is 1.
    n_row : int, optional
        Number of rows. The default is 1.
    save : boolean, optional
        "True" to save the image. The default is False.

        e.g. t-SNE - Clustering.pdf

    Returns
    -------
    ax : matplotlib axis object
        Axis containing the plot.
        Plots and (saves) a scatter plot of the data with dimensionality reduction with
        cluster markers in PDF format.
    """
    # Create a DataFrame for easy use with Seaborn
    coords = np.asarray(X_reduced)
    plot_data = prepare_cluster_plot_data(
        coords, labels, columns=[f"t-SNE_{i + 1}" for i in range(2)]
    )

    valid_points = plot_data.valid_points
    anomalies = plot_data.anomalies

    # Create the plot
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=img_size_inches(figsize))
        if show_title and title:
            ax.set_title(title)
        ax.set_xlabel(x_label)
    else:
        fig = ax.get_figure()
        panel_idx = max(0, i - 1)
        letter = string.ascii_lowercase[panel_idx % len(string.ascii_lowercase)]
        ax.set_xlabel(f"{x_label}\n({letter})")
        if show_title:
            ax.set_title(subtitle if subtitle else title)

    # Use Seaborn scatter plot with hue and style parameters
    if not valid_points.empty:
        sns.scatterplot(
            data=valid_points,
            x="t-SNE_1",
            y="t-SNE_2",
            hue="Labels",
            style="Labels",
            hue_order=plot_data.cluster_order,
            style_order=plot_data.cluster_order,
            palette=plot_data.palette,
            markers=plot_data.markers,
            ax=ax,
        )

    # Scatter points with label '-1' separately as red 'x'
    if not anomalies.empty:
        sns.scatterplot(
            data=anomalies,
            x="t-SNE_1",
            y="t-SNE_2",
            color="r",
            marker="x",
            linewidth=1.5,
            label="-1 (Noise)",
            ax=ax,
        )

    # Set y-axis label only for the first plot of each row
    if (i - 1) % max(n_col, 1) == 0:
        ax.set_ylabel(y_label)
    else:
        ax.set_ylabel("")

    ax.grid(True)
    ax.set_axisbelow(True)  # Set grid lines behind the data points

    # Save the image in figure_path
    if save:
        save_fig(fig, figure_path)
    if show:
        plt.show()
    if own_fig:
        plt.close(fig)

    return ax


def plot_cluster_tsne_3d(
    labels,
    X_reduced,
    figure_path,
    title="t-SNE 3D Clustering",
    subtitle="",
    x_label="t-SNE Dimension 1",
    y_label="t-SNE Dimension 2",
    z_label="t-SNE Dimension 3",
    width=180,
    height=120,
    save=False,
):
    """
    Parameters
    ----------
    labels : array
        Labels of the clusters obtained by k-means or dbscan.
    X_reduced : array
        Dimensionality reduction set obtained with t-SNE and used for clustering training.
    figure_path : str
        Directory to save the figure.
    title : str, optional
        Title of the image to display and save. The default is 't-SNE 3D Clustering'.
    x_label : str, optional
        Label for the x-axis. The default is 't-SNE Dimension 1'.
    y_label : str, optional
        Label for the y-axis. The default is 't-SNE Dimension 2'.
    z_label : str, optional
        Label for the z-axis. The default is 't-SNE Dimension 3'.
    subtitle : str, optional
        Subtitle for each of the subplots. The default is ''.
    width : int or float, optional
        Width of the figure in millimeters. The default is 180
    height : int or float, optional
        Height of the figure in millimeters. The default is 120
    save : boolean, optional
        "True" to save the image. The default is False.

        e.g. t-SNE 3D - Clustering.pdf

    Returns
    -------
    ax : matplotlib axis object
        Axis containing the plot.
        Plots and (saves) a 3D scatter plot of the data with dimensionality reduction
        and cluster markers in PDF format.
    """
    # Create a DataFrame for easy use with Seaborn
    tsne_df = pd.DataFrame(X_reduced, columns=[f"t-SNE_{i + 1}" for i in range(3)])
    tsne_df["Labels"] = labels

    # Masks to change markers
    valid_points = tsne_df[tsne_df["Labels"] != -1]
    anomalies = tsne_df[tsne_df["Labels"] == -1]

    # Count the number of unique labels in the DataFrame
    num_labels = valid_points["Labels"].nunique()

    # Define custom markers for each class
    markers = ["o", "s", "^", "v", "D", "p"]  # Customize the markers as desired
    palette = sns.color_palette()

    # Customize the markers list to match the number of unique labels
    markers = markers[:num_labels]
    palette = palette[:num_labels]

    # Create the plot
    figsize_inches = (width / 25.4, height / 25.4)
    fig = plt.figure(figsize=figsize_inches, tight_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_zlabel(z_label)

    # Plot valid points with different markers and colors
    for label, marker, color in zip(valid_points["Labels"].unique(), markers, palette):
        subset = valid_points[valid_points["Labels"] == label]
        ax.scatter(
            subset["t-SNE_1"],
            subset["t-SNE_2"],
            subset["t-SNE_3"],
            label=f"Class {label}",
            marker=marker,
            color=color,
        )

    # Scatter points with label '-1' separately as red 'x'
    ax.scatter(
        anomalies["t-SNE_1"],
        anomalies["t-SNE_2"],
        anomalies["t-SNE_3"],
        c="r",
        marker="x",
        label="Anomalies",
    )

    # Save the image in figure_path
    if save:
        figure_filename = f"{title}.pdf"
        figure_path_name = os.path.join(figure_path, figure_filename)
        plt.savefig(figure_path_name, format="pdf", bbox_inches="tight")

    plt.show()

    return ax


def plot_dbi(
    dbi_kmeans,
    dbi_dbscan,
    width=90,
    height=60,
    ax=None,
    i=1,
    n_col=1,
    n_row=1,
    k_min=2,
    figure_path="Davies-Bouldin Index.pdf",
    save=False,
    show=False,
):
    """
    Parameters
    ----------
    dbi_kmeans : array, list
        DBI scores obtained by k-means.
    dbi_dbscan : array, list
        DBI scores obtained by DBSCAN.
    figure_path : str
        Directory to save the figure.
    k_min : int, optional
        Minimum number of clusters. The default is 2.
    width : int or float, optional
        Width of the figure in millimeters. The default is 90
    height : int or float, optional
        Height of the figure in millimeters. The default is 60
    ax : axes, optional
        Axes subplot. The default is None.
    i : int, optional
        Counter for plotting each subplot. The default is 1.
    n_col : int, optional
        Number of columns. The default is 1.
    n_row : int, optional
        Number of rows. The default is 1.
    save : boolean, optional
        "True" to save the image. The default is False.

    Returns
    -------
    ax : axes
        Subplot of the figure.
        Plots and (saves) a diagram of the DBI scores for k-means and DBSCAN in PDF format.
    """
    # Create a DataFrame with the labels
    n_k = len(dbi_kmeans)
    k_max = k_min + n_k
    kmeans_k = range(k_min, k_min + len(dbi_kmeans))
    dbscan_k = range(k_min, k_min + len(dbi_dbscan))

    dbi_kmeans_df = pd.DataFrame(
        {
            "k": kmeans_k,
            "DBI": dbi_kmeans,
            "Algorithm": "k-means",
        }
    )

    dbi_dbscan_df = pd.DataFrame(
        {
            "k": dbscan_k,
            "DBI": dbi_dbscan,
            "Algorithm": "DBSCAN",
        }
    )

    dbi_scores = pd.concat(
        [dbi_kmeans_df, dbi_dbscan_df],
        ignore_index=True,
    )

    # Define custom markers for each class
    markers = MARKER_LIST[:n_k]

    # Plotting with Seaborn scatter plot
    figsize_inches = (width / 25.4, height / 25.4)
    if ax is None:
        _, ax = plt.subplots(figsize=figsize_inches, tight_layout=True)
        ax.set_xlabel("Number of Clusters")
        ax.set_title("Davies-Bouldin Index for Different Cluster Numbers")

    elif i > n_col * (n_row - 1):
        ax.set_xlabel("Number of Clusters\n(" + string.ascii_lowercase[i - 1] + ")")

    else:
        ax.set_xlabel("(" + string.ascii_lowercase[i - 1] + ")")

    # Create the plot
    sns.lineplot(
        x="k",
        y="DBI",
        hue="Algorithm",
        style="Algorithm",
        data=dbi_scores,
        markers=markers,
        palette=sns.color_palette(n_colors=n_k),
        ax=ax,
    )

    # Set y-axis label only for the first plot of each row
    if (i - 1) % n_col == 0:
        ax.set_ylabel("Davies-Bouldin Index")
    else:
        ax.set_ylabel("")

    # Set x-axis ticks to display only integer values
    ax.set_xticks(range(k_min, k_max + 1))
    ax.grid()
    ax.set_axisbelow(True)  # Set grid lines behind the data points

    # Save the image in figure_path
    if save:
        fig_format = figure_path.name.split(".")[-1]
        plt.savefig(figure_path, format=fig_format, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()
    return ax


def plot_cluster_test_id(
    data,
    test_id,
    feat_x,
    feat_y,
    figure_path="Test ID Clustering.pdf",
    title=None,
    subtitle=None,
    x_label=None,
    y_label=None,
    width=90,
    height=60,
    ax=None,
    i=1,
    n_col=1,
    save=False,
    show=False,
):
    data = data[data["test_id"] == test_id]

    # Masks to change markers
    valid_points = data[data["label"] != -1]
    anomalies = data[data["label"] == -1]

    # Count the number of unique labels in the DataFrame
    num_labels = valid_points["label"].nunique()

    # Define custom markers for each class
    palette = sns.color_palette()
    # Customize the markers list to match the number of unique labels
    markers = MARKER_LIST[:num_labels]
    palette = palette[:num_labels]

    # Create a figure
    figsize_inches = (width / 25.4, height / 25.4)

    # If there is just one plot and set the title
    if ax is None:
        _, ax = plt.subplots(figsize=figsize_inches, tight_layout=True)
        if title is None:
            ax.set_title(f"{feat_x} vs {feat_y} - Clustering")
        else:
            ax.set_title(title)
        if x_label is None:
            ax.set_xlabel(feat_x)
        else:
            ax.set_xlabel(x_label)

    else:
        if x_label is None:
            ax.set_xlabel(f"{feat_x}\n(" + string.ascii_lowercase[i - 1] + ")")
        else:
            ax.set_xlabel(x_label + "\n(" + string.ascii_lowercase[i - 1] + ")")
        # Title for each test id
        if subtitle is not None:
            ax.set_title(subtitle)
        else:
            ax.set_title(f"{feat_x} vs {feat_y}")

    # Use Seaborn scatter plot with hue and style parameters
    sns.scatterplot(
        x=valid_points[feat_x],
        y=valid_points[feat_y],
        hue="label",
        style="label",
        data=valid_points,
        palette=palette,
        markers=markers,
        ax=ax,
    )

    # Scatter points with label '-1' separately as red 'x'
    if not anomalies.empty:
        sns.scatterplot(
            x=anomalies[feat_x],
            y=anomalies[feat_y],
            hue="label",
            style="label",
            data=anomalies,
            palette=["r"],
            markers="x",
            linewidth=1.5,
            ax=ax,
        )

    # Set y-axis label only for the first plot of each row
    if (i - 1) % n_col == 0:
        if y_label is None:
            ax.set_ylabel(feat_y)
        else:
            ax.set_ylabel(y_label)
    else:
        ax.set_ylabel("")

    # Logarithmic scale if you choose energy
    if feat_x == "energy":
        ax.set_xscale("log")

    if feat_y == "energy":
        ax.set_yscale("log")

    # Activate the grid
    ax.grid()
    ax.set_axisbelow(True)  # Set grid lines behind the data points

    # Save the image in figure_path
    if save:
        fig_format = figure_path.name.split(".")[-1]
        plt.savefig(figure_path, format=fig_format, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    return ax


def normalize_dbscan_results(raw_results: Any) -> pd.DataFrame:
    """Convert `grid_search_dbscan` output into a clean summary DataFrame."""
    if raw_results is None:
        return pd.DataFrame()

    if isinstance(raw_results, pd.DataFrame):
        df = raw_results.copy()
    elif isinstance(raw_results, list):
        df = pd.DataFrame(raw_results)
    elif isinstance(raw_results, dict):
        df = (
            pd.DataFrame([raw_results])
            if not all(
                isinstance(v, (list, tuple, np.ndarray)) for v in raw_results.values()
            )
            else pd.DataFrame(raw_results)
        )
    else:
        return pd.DataFrame()

    if df.empty:
        return df

    df = df.copy()
    df.insert(0, "model_index", range(len(df)))

    rename_map = {
        "Epsilon": "epsilon",
        "Number of Clusters": "n_clusters",
        "Number of Anomalies": "n_noise",
        "Percentage of Anomalies": "noise_pct",
        "Labels Distribution": "labels_distribution",
        "Silhouette Score": "silhouette",
        "DBI Score": "dbi",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    return df


def normalize_kmeans_results(raw_results: Any) -> pd.DataFrame:
    """Convert `kmeans_results` dict/DataFrame into a tidy summary table."""
    if raw_results is None:
        return pd.DataFrame()

    if isinstance(raw_results, pd.DataFrame):
        return raw_results.copy()

    if isinstance(raw_results, dict):
        sil = raw_results.get("silhouette_scores") or raw_results.get("silhouette")
        dbi = raw_results.get("dbi_kmeans") or raw_results.get("dbi")
        if sil is not None and dbi is not None:
            sil_list = list(sil)
            dbi_list = list(dbi)
            n = min(len(sil_list), len(dbi_list))
            # K-means sweeps typically start at k = 2
            return pd.DataFrame(
                {
                    "k": list(range(2, 2 + n)),
                    "silhouette": sil_list[:n],
                    "dbi": dbi_list[:n],
                }
            )
        return pd.DataFrame([raw_results])

    return pd.DataFrame()


def plot_dbscan_metrics(
    dbscan_df: pd.DataFrame,
    fig_path: Path,
    figsize: tuple[float, float] = IMG_SIZE,
    show_title: bool = True,
    show: bool = False,
    save: bool = True,
) -> None:
    """Plot Silhouette and DBI across candidate DBSCAN model indices."""
    if dbscan_df.empty or not {"silhouette", "dbi"}.issubset(dbscan_df.columns):
        return

    fig, axes = plt.subplots(
        2,
        1,
        figsize=img_size_inches((figsize[0], max(figsize[1] * 1.6, 95.0))),
        sharex=True,
        constrained_layout=True,
    )

    x_vals = dbscan_df["model_index"].to_numpy()
    axes[0].plot(x_vals, dbscan_df["silhouette"], marker="o", linewidth=1.2)
    axes[0].set_ylabel("Silhouette [-]")
    axes[0].grid(True)
    axes[0].set_axisbelow(True)
    if show_title:
        axes[0].set_title("DBSCAN Grid Search Validity")

    axes[1].plot(x_vals, dbscan_df["dbi"], marker="s", linewidth=1.2)
    axes[1].set_xlabel("Candidate Model Index")
    axes[1].set_ylabel("DBI [-]")
    axes[1].grid(True)
    axes[1].set_axisbelow(True)

    if save:
        save_fig(fig, fig_path)
    if show:
        plt.show()
    plt.close(fig)
