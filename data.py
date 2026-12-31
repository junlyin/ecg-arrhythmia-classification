from collections import Counter
from pathlib import Path

import numpy as np
import wfdb

from config import AAMI_MAP, DATA_DIR


def load_record(record_id: str):
    record_path = str(DATA_DIR / record_id)
    record = wfdb.rdrecord(record_path)
    annotation = wfdb.rdann(record_path, "atr")

    if "MLII" in record.sig_name:
        lead_index = record.sig_name.index("MLII")
    else:
        lead_index = 0

    signal = record.p_signal[:, lead_index].astype(float)
    return signal, annotation, record.sig_name[lead_index]


def symbol_to_aami(symbol: str):
    for aami_label, symbols in AAMI_MAP.items():
        if symbol in symbols:
            return aami_label
    return None


def beat_annotations(annotation):
    samples = []
    labels = []
    for sample, symbol in zip(annotation.sample, annotation.symbol):
        aami_label = symbol_to_aami(symbol)
        if aami_label is not None:
            samples.append(int(sample))
            labels.append(aami_label)
    return np.asarray(samples, dtype=int), labels


def database_summary(record_ids):
    label_counter = Counter()
    total_samples = 0
    record_lengths = {}

    for record_id in record_ids:
        signal, annotation, _ = load_record(record_id)
        samples, labels = beat_annotations(annotation)
        label_counter.update(labels)
        total_samples += len(signal)
        record_lengths[record_id] = len(signal)

    return {
        "record_count": len(record_ids),
        "sampling_rate_hz": 360,
        "total_signal_samples": total_samples,
        "total_duration_minutes": total_samples / 360 / 60,
        "beat_count": sum(label_counter.values()),
        "label_counts": dict(label_counter),
        "record_lengths": record_lengths,
    }
