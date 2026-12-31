import json

import numpy as np
import pandas as pd

from config import (
    CLASS_ORDER,
    DATA_DIR,
    DS1_RECORDS,
    DS2_RECORDS,
    EXCLUDED_PACED_RECORDS,
    FS,
    PLOTS_DIR,
    RESULTS_DIR,
)
from data import beat_annotations, database_summary, load_record
from features import segment_and_extract
from models import build_models, evaluate_model
from plots import plot_class_distribution, plot_confusion_matrix, plot_preprocessing
from preprocessing import match_detected_to_annotations, pan_tompkins_detect, preprocess_ecg


def safe_ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def save_json(path, payload):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, default=float)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    all_records = sorted(
        path.stem for path in DATA_DIR.glob("*.hea")
    )
    database_stats = database_summary(all_records)
    database_stats["excluded_paced_records"] = EXCLUDED_PACED_RECORDS
    save_json(RESULTS_DIR / "database_summary.json", database_stats)

    detection_rows = []
    feature_rows = []

    for record_id in DS1_RECORDS + DS2_RECORDS:
        signal, annotation, lead_name = load_record(record_id)
        filtered_signal, _ = preprocess_ecg(signal, FS)
        detected_peaks = pan_tompkins_detect(filtered_signal, FS)
        annotation_samples, annotation_labels = beat_annotations(annotation)
        matches, _ = match_detected_to_annotations(
            detected_peaks, annotation_samples
        )

        true_positive = len(matches)
        false_positive = len(detected_peaks) - true_positive
        false_negative = len(annotation_samples) - true_positive

        detection_rows.append(
            {
                "record_id": record_id,
                "lead": lead_name,
                "detected_peaks": len(detected_peaks),
                "annotated_beats": len(annotation_samples),
                "true_positive": true_positive,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "sensitivity": safe_ratio(true_positive, len(annotation_samples)),
                "positive_predictive_value": safe_ratio(
                    true_positive, len(detected_peaks)
                ),
            }
        )

        feature_rows.extend(
            segment_and_extract(
                record_id,
                filtered_signal,
                detected_peaks,
                annotation_samples,
                annotation_labels,
                matches,
            )
        )

        if record_id == "100":
            plot_preprocessing(
                record_id,
                signal,
                filtered_signal,
                detected_peaks,
                annotation_samples,
                PLOTS_DIR / "ecg_preprocessing_record_100.png",
            )

    detection_df = pd.DataFrame(detection_rows)
    detection_df.to_csv(RESULTS_DIR / "rpeak_detection.csv", index=False)

    features_df = pd.DataFrame(feature_rows)
    features_df.to_csv(RESULTS_DIR / "features.csv", index=False)

    train_df = features_df[features_df["record_id"].isin(DS1_RECORDS)].copy()
    test_df = features_df[features_df["record_id"].isin(DS2_RECORDS)].copy()

    plot_class_distribution(
        train_df,
        test_df,
        PLOTS_DIR / "class_distribution.png",
    )

    excluded_columns = ["record_id", "peak_sample", "label", "binary_label"]
    feature_columns = [column for column in features_df.columns if column not in excluded_columns]

    tasks = {
        "binary_normal_vs_abnormal": {
            "y_train": train_df["binary_label"].to_numpy(),
            "y_test": test_df["binary_label"].to_numpy(),
            "labels": [0, 1],
            "target_names": ["Normal", "Abnormal"],
            "plot_labels": ["Normal", "Abnormal"],
        },
        "multiclass_aami": {
            "y_train": train_df["label"].to_numpy(),
            "y_test": test_df["label"].to_numpy(),
            "labels": CLASS_ORDER,
            "target_names": CLASS_ORDER,
            "plot_labels": CLASS_ORDER,
        },
    }

    all_metrics = {}
    metric_table_rows = []

    for task_name, task_info in tasks.items():
        x_train = train_df[feature_columns]
        x_test = test_df[feature_columns]
        y_train = task_info["y_train"]
        y_test = task_info["y_test"]

        task_metrics = {}
        for model_name, model in build_models().items():
            model.fit(x_train, y_train)
            metrics, confusion_matrix, y_pred = evaluate_model(
                model,
                x_test,
                y_test,
                task_info["labels"],
                task_info["target_names"],
            )
            task_metrics[model_name] = metrics

            safe_model_name = "rf" if "随机森林" in model_name else "svm"
            english_model_name = "Random Forest" if safe_model_name == "rf" else "Linear SVM"
            plot_confusion_matrix(
                confusion_matrix,
                task_info["plot_labels"],
                f"{english_model_name} - {task_name}",
                PLOTS_DIR / f"confusion_{task_name}_{safe_model_name}.png",
                normalize=True,
            )

            report_text = pd.DataFrame(metrics["per_class"]).T.to_csv()
            with open(
                RESULTS_DIR / f"classification_report_{task_name}_{safe_model_name}.csv",
                "w",
                encoding="utf-8",
                newline="",
            ) as file:
                file.write(report_text)

            metric_table_rows.append(
                {
                    "task": task_name,
                    "model": model_name,
                    "accuracy": metrics["accuracy"],
                    "weighted_precision": metrics["weighted_precision"],
                    "weighted_recall": metrics["weighted_recall"],
                    "weighted_f1": metrics["weighted_f1"],
                    "macro_f1": metrics["macro_f1"],
                }
            )

        all_metrics[task_name] = task_metrics

    metrics_table = pd.DataFrame(metric_table_rows)
    metrics_table.to_csv(RESULTS_DIR / "metrics_table.csv", index=False)

    detection_summary = {
        "records": len(detection_df),
        "mean_sensitivity": float(detection_df["sensitivity"].mean()),
        "mean_positive_predictive_value": float(
            detection_df["positive_predictive_value"].mean()
        ),
        "total_detected_peaks": int(detection_df["detected_peaks"].sum()),
        "total_annotated_beats": int(detection_df["annotated_beats"].sum()),
        "total_true_positive": int(detection_df["true_positive"].sum()),
        "total_false_positive": int(detection_df["false_positive"].sum()),
        "total_false_negative": int(detection_df["false_negative"].sum()),
    }

    split_summary = {
        "train_records": DS1_RECORDS,
        "test_records": DS2_RECORDS,
        "train_beats": int(len(train_df)),
        "test_beats": int(len(test_df)),
        "train_label_counts": train_df["label"].value_counts().to_dict(),
        "test_label_counts": test_df["label"].value_counts().to_dict(),
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
    }

    save_json(RESULTS_DIR / "detection_summary.json", detection_summary)
    save_json(RESULTS_DIR / "split_summary.json", split_summary)
    save_json(RESULTS_DIR / "metrics.json", all_metrics)

    print("实验完成。")
    print(metrics_table.to_string(index=False))
    print("\nR 峰检测汇总：")
    print(json.dumps(detection_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
