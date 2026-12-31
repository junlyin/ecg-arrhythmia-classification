import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import FS


def plot_preprocessing(record_id, raw_signal, filtered_signal, detected_peaks, annotation_samples, output_path):
    duration_seconds = 10
    end_sample = min(len(raw_signal), duration_seconds * FS)
    time_axis = np.arange(end_sample) / FS

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(time_axis, raw_signal[:end_sample], color="#444444", linewidth=0.8)
    axes[0].set_title(f"Record {record_id}: Raw ECG")
    axes[0].set_ylabel("Amplitude (mV)")

    axes[1].plot(time_axis, filtered_signal[:end_sample], color="#1f77b4", linewidth=0.9)
    detected_in_window = detected_peaks[detected_peaks < end_sample]
    annotations_in_window = annotation_samples[annotation_samples < end_sample]
    axes[1].scatter(
        detected_in_window / FS,
        filtered_signal[detected_in_window],
        color="#d62728",
        s=35,
        marker="o",
        label="Detected R-peaks",
        zorder=3,
    )
    axes[1].scatter(
        annotations_in_window / FS,
        filtered_signal[annotations_in_window],
        color="#2ca02c",
        s=28,
        marker="x",
        label="Expert annotations",
        zorder=4,
    )
    axes[1].set_title("0.5-40 Hz filtered ECG and R-peak detection")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Amplitude (mV)")
    axes[1].legend(loc="upper right", frameon=False)

    for axis in axes:
        axis.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_class_distribution(train_df, test_df, output_path):
    train_counts = train_df["label"].value_counts().reindex(["N", "S", "V", "F"]).fillna(0)
    test_counts = test_df["label"].value_counts().reindex(["N", "S", "V", "F"]).fillna(0)

    plot_df = pd.DataFrame(
        {
            "Training set": train_counts,
            "Test set": test_counts,
        }
    )
    ax = plot_df.plot(kind="bar", figsize=(8, 5), color=["#4c78a8", "#f58518"])
    ax.set_title("Beat class distribution after matching and segmentation")
    ax.set_xlabel("AAMI beat class")
    ax.set_ylabel("Number of beats")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm, labels, title, output_path, normalize=True):
    matrix = cm.astype(float)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)
        fmt = ".2f"
    else:
        fmt = "d"

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
