"""
Created on Tue Jan  9 11:09:45 2024

@author: bbarmac
"""

from __future__ import annotations

import csv
import os
import string
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mylib import (  # type: ignore
    IMG_SIZE,
    get_active_palette,
    img_size_inches,
    resolve_save_target,
    save_fig,
)

from utils.unsupervised_functions import prepare_cluster_plot_data


def force_data(
    path: str | Path,
    section: list[float] | None = None,
    test_id: str | None = None,
) -> pd.DataFrame:
    """
    Parameters
    ----------
    path : str or Path
        Directory where the force MTS CSV files are stored.
    section : list or array, optional
        Width and thickness measurements of the specimen in mm. Defaults to [22, 2.4].
    test_id : str, optional
        Identifier assigned to the loaded test. Defaults to the CSV filename stem.

    Returns
    -------
    force_df : DataFrame
        DataFrame containing force, displacement, time, stress, and test_id data.
    """
    if section is None:
        section = [22, 2.4]

    files = os.listdir(path)
    forces_list: list[pd.DataFrame] = []

    for item in files:
        if not item.endswith(".csv"):
            continue

        force_filename_path = Path(path) / item

        # Find the first row whose first column is numeric
        with force_filename_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file, delimiter=";")

            for row_number, row in enumerate(reader):
                if not row:
                    continue

                first_value = row[0].strip().replace(",", ".")
                try:
                    float(first_value)
                    first_data_row = row_number
                    break
                except ValueError:
                    continue
            else:
                raise ValueError(f"No numeric data found in {force_filename_path}")

        # Read from the first numeric row
        force = pd.read_csv(
            force_filename_path,
            sep=";",
            skiprows=first_data_row,
            header=None,
            names=["Crosshead [mm]", "Load [kN]", "Time [s]"],
            decimal=",",
        )

        # Add a row of zeros where the test starts
        new_row = pd.Series(0, index=force.columns)
        force = pd.concat([pd.DataFrame([new_row]), force], ignore_index=True)

        # Stress
        area = np.prod(section)
        force["Stress [MPa]"] = force["Load [kN]"] * 1000 / area

        # Add the test id column
        current_test_id = item.split(".")[0] if test_id is None else test_id
        force["test_id"] = current_test_id
        forces_list.append(force)

    if not forces_list:
        print(f"[INFO] No .csv files found in {path}. Please check the directory.")
        return pd.DataFrame()

    return pd.concat(forces_list, ignore_index=True)


def plot_stress_hits(
    data: pd.DataFrame,
    force: pd.DataFrame | None,
    test_id: str,
    figure_path: str | Path | None = "Stress and Cumulative hits vs Time.pdf",
    *,
    by_label: bool = True,
    plot_type: str = "line",
    x: str = "time",
    title: str | None = None,
    subtitle: str | None = None,
    show_title: bool = True,
    x_label: str = "Time [s]",
    y_label: str = "Cumulative hits",
    y_label_right: str = "Stress [MPa]",
    use_log_scale: bool = False,
    limits: tuple[float | None, float | None, float | None]
    | list[float | None]
    | None = None,
    figsize: tuple[float, float] = IMG_SIZE,
    ax: plt.Axes | None = None,
    i: int = 1,
    n_col: int = 1,
    save: bool = False,
    show: bool = False,
) -> plt.Axes:
    """
    Unified plot for cumulative AE hits and mechanical stress vs. time for a given `test_id`,
    supporting both clustered (`by_label=True`) and unclustered (`by_label=False`) modes.
    `figsize` is specified in millimeters `(width, height)`.
    """
    if limits is None:
        time_limit, hits_limit, stress_limit = [None, None, None]
    else:
        time_limit, hits_limit, stress_limit = limits

    condition = data["test_id"] == test_id
    condition_force = force["test_id"] == test_id

    filtered_hits = data.loc[condition].copy()
    filtered_force = force[condition_force]

    use_cluster_mode = by_label and ("label" in filtered_hits.columns)
    if use_cluster_mode:
        labels_series = filtered_hits["label"]
        plot_data = prepare_cluster_plot_data(filtered_hits, labels_series)
        y = "cumulative_label"
        valid_points = plot_data.valid_points
        anomalies = plot_data.anomalies
        primary_color = (
            plot_data.palette[0] if plot_data.palette else get_active_palette(1)[0]
        )
        
    else:
        plot_data = None
        y = "cumulative_hits"
        valid_points = filtered_hits
        anomalies = filtered_hits.iloc[0:0]
        primary_color = get_active_palette(1)[0]

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=img_size_inches(figsize))
        if show_title:
            default_title = (
                f"Stress and Cumulative hits vs Time - Clustering - {test_id}"
                if use_cluster_mode
                else f"Stress and Cumulative hits vs Time - {test_id}"
            )
            ax.set_title(default_title if title is None else title)
        ax.set_xlabel(x_label)
    else:
        fig = ax.get_figure()
        ax.set_xlabel(x_label + "\n(" + string.ascii_lowercase[i - 1] + ")")
        if show_title:
            ax.set_title(subtitle if subtitle is not None else test_id)

    if not valid_points.empty:
        plot_kwargs = (
            {
                "hue": "label",
                "style": "label",
                "hue_order": plot_data.cluster_order,
                "style_order": plot_data.cluster_order,
                "palette": plot_data.palette,
                "markers": plot_data.markers,
            }
            if use_cluster_mode and plot_data is not None
            else {"color": primary_color, "label": "hits"}
        )
        if plot_type == "line":
            plot_kwargs["markers"] = False  # Disable markers for line plots
            sns.lineplot(
                data=valid_points,
                x=x,
                y=y,
                linewidth=1,
                ax=ax,
                **plot_kwargs,
            )
        else:
            sns.scatterplot(
                data=valid_points,
                x=x,
                y=y,
                linewidth=0.2,
                s=20,
                ax=ax,
                **plot_kwargs,
            )

    if not anomalies.empty:
        ax.scatter(
            anomalies[x],
            anomalies[y],
            color="r",
            marker="x",
            linewidths=1.0,
            label="-1 (Noise)",
            zorder=5,
        )

    if use_log_scale:
        ax.set_yscale("log")

    if time_limit is not None:
        ax.set_xlim(left=0, right=float(time_limit) * 1.05)

    if (i - 1) % max(n_col, 1) == 0:
        ax.set_ylabel(y_label)
    else:
        ax.set_ylabel("")

    if not use_log_scale:
        if hits_limit is not None:
            ax.set_ylim(bottom=0, top=float(hits_limit) * 1.1)
        elif not filtered_hits.empty and y in filtered_hits.columns:
            max_y = float(filtered_hits[y].max())
            if max_y > 0:
                ax.set_ylim(bottom=0, top=max_y * 1.1)

    ax2 = ax.twinx()
    sns.lineplot(
        x="Time [s]",
        y="Stress [MPa]",
        data=filtered_force,
        ax=ax2,
        linewidth=1,
        color="black",
        label="Stress",
    )

    if stress_limit is not None:
        ax2.set_ylim(bottom=0, top=float(stress_limit) * 1.1)
    else:
        max_stress = float(filtered_force["Stress [MPa]"].max())
        if max_stress > 0:
            ax2.set_ylim(bottom=0, top=max_stress * 1.1)

    if i % max(n_col, 1) == 0:
        ax2.set_ylabel(y_label_right)
    else:
        ax2.set_ylabel("")

    handles, legends = [], []
    for ax_temp in (ax, ax2):
        for handle, leg_label in zip(*ax_temp.get_legend_handles_labels()):
            handles.append(handle)
            legends.append(leg_label)

    if i == 1 and handles:
        ax2.legend(handles, legends, loc="upper left")
    elif ax2.get_legend() is not None:
        ax2.get_legend().remove()

    if ax.get_legend() is not None:
        ax.get_legend().remove()

    ax.grid(True, linestyle="-", alpha=0.7)
    ax.set_axisbelow(True)

    if save:
        save_fig(fig, figure_path)
    if show:
        plt.show()
    if own_fig:
        plt.close(fig)

    return ax


def plot_feature_time_histogram(
    data,
    figure_path=None,
    title="Feature distribution vs Normalized time",
    x="time_norm",
    y="peak_freq",
    x_label="Normalized time",
    y_label="Peak frequency [kHz]",
    subtitle=None,
    figsize: tuple[float, float] = IMG_SIZE,
    ax=None,
    i=1,
    n_col=1,
    save=False,
):
    """
    Plot and optionally save a 2D histogram of feature distribution vs normalized time.
    `figsize` is specified in millimeters `(width, height)`.
    """
    data = data[data["time_norm"] < 0.99]

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=img_size_inches(figsize))
        ax.set_title(f"{y} vs Normalized time")
        ax.set_xlabel(x_label)
    else:
        fig = ax.get_figure()
        ax.set_xlabel(x_label + "\n(" + string.ascii_lowercase[i - 1] + ")")
        ax.set_title(subtitle if subtitle is not None else y)

    sns.histplot(
        data=data,
        x=x,
        y=y,
        bins=60,
        pmax=0.95,
        cmap="rainbow",
        cbar=True,
        ax=ax,
    )

    ax.set_ylabel(y_label)
    ax.grid(True, linestyle="-", alpha=0.7)
    ax.set_axisbelow(True)

    if save:
        default_name = f"{title} - {y}.pdf" if own_fig else f"{title}.pdf"
        save_fig(fig, resolve_save_target(figure_path, default_name))

    return ax


def plot_feature_histogram(
    data,
    figure_path=None,
    title="Feature distribution vs Normalized time",
    x="peak_freq",
    x_label="Peak frequency [kHz]",
    subtitle=None,
    figsize: tuple[float, float] = IMG_SIZE,
    ax=None,
    i=1,
    n_col=1,
    save=False,
):
    """
    Plot and optionally save a 1D histogram of a feature distribution.
    `figsize` is specified in millimeters `(width, height)`.
    """
    primary_color = get_active_palette(1)[0]

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=img_size_inches(figsize))
        ax.set_title(f"{x} Histogram")
        ax.set_xlabel(x_label)
    else:
        fig = ax.get_figure()
        ax.set_xlabel(x_label + "\n(" + string.ascii_lowercase[i - 1] + ")")
        ax.set_title(subtitle if subtitle is not None else x)

    sns.histplot(
        data=data,
        x=x,
        bins=40,
        pmax=0.95,
        color=primary_color,
        ax=ax,
    )

    if (i - 1) % n_col == 0:
        ax.set_ylabel("Event count")
    else:
        ax.set_ylabel("")

    ax.grid(True, linestyle="-", alpha=0.7)
    ax.set_axisbelow(True)

    if save:
        default_name = f"{title} - {x}.pdf" if own_fig else f"{title}.pdf"
        save_fig(fig, resolve_save_target(figure_path, default_name))

    return ax


def limit_finder(data, force, test_ids=None, by_label=True):
    """
    Compute upper axis limits [time_limit, hits_limit, stress_limit] across labeled tests.
    """
    if test_ids is None:
        test_ids = data["test_id"].unique()
    condition = data["test_id"].isin(test_ids)
    condition_force = force["test_id"].isin(test_ids)

    filtered_hits = data.loc[condition].copy()
    filtered_force = force[condition_force]

    max_value_time = filtered_hits["time"].max()
    if by_label:
        max_value_hits = filtered_hits["cumulative_label"].max()
    else:
        max_value_hits = filtered_hits["cumulative_hit_count"].max()
    max_value_stress = filtered_force["Stress [MPa]"].max()

    return [max_value_time, max_value_hits, max_value_stress]


def reorder_hits(hits, y, y_pred):
    """
    Order hits and predicted class labels by ascending time.
    """
    y_pred_df = pd.Series(y_pred, name="Class")

    hits = hits.loc[y.index].reset_index(drop=True)
    hits = hits.drop("Class", axis=1)

    hits_and_pred = pd.concat([hits, y_pred_df], axis=1)
    hits_and_pred = hits_and_pred.sort_values(by="time", ascending=True)

    hits_ordered = hits_and_pred.drop("Class", axis=1)
    y_pred_ordered = hits_and_pred["Class"].copy()

    return hits_ordered, y_pred_ordered
