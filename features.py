import numpy as np
from scipy.stats import kurtosis, skew

from config import BEFORE_R_SAMPLES, FS


def spectral_band_powers(beat, fs):
    n_samples = len(beat)
    frequencies = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    power = np.abs(np.fft.rfft(beat)) ** 2

    low_mask = (frequencies >= 0.5) & (frequencies <= 10.0)
    high_mask = (frequencies > 10.0) & (frequencies <= 40.0)
    low_power = float(np.trapezoid(power[low_mask], frequencies[low_mask]))
    high_power = float(np.trapezoid(power[high_mask], frequencies[high_mask]))
    total_power = low_power + high_power + 1e-12

    return {
        "spectral_low_power": low_power,
        "spectral_high_power": high_power,
        "spectral_high_low_ratio": high_power / (low_power + 1e-12),
        "spectral_low_ratio": low_power / total_power,
    }


def extract_beat_features(beat, previous_rr_samples, next_rr_samples):
    beat = np.asarray(beat, dtype=float)
    qrs_left = max(0, BEFORE_R_SAMPLES - 40)
    qrs_right = min(len(beat), BEFORE_R_SAMPLES + 40)
    qrs_segment = beat[qrs_left:qrs_right]

    features = {
        "rr_previous_s": previous_rr_samples / FS,
        "rr_next_s": next_rr_samples / FS,
        "rr_mean_s": (previous_rr_samples + next_rr_samples) / (2 * FS),
        "rr_ratio_previous_next": previous_rr_samples / (next_rr_samples + 1e-12),
        "rr_difference_s": abs(previous_rr_samples - next_rr_samples) / FS,
        "beat_mean_mv": float(np.mean(beat)),
        "beat_std_mv": float(np.std(beat)),
        "beat_variance_mv2": float(np.var(beat)),
        "beat_skewness": float(skew(beat)),
        "beat_kurtosis": float(kurtosis(beat)),
        "beat_min_mv": float(np.min(beat)),
        "beat_max_mv": float(np.max(beat)),
        "beat_peak_to_peak_mv": float(np.ptp(beat)),
        "beat_energy_mv2": float(np.sum(beat ** 2)),
        "r_amplitude_mv": float(beat[BEFORE_R_SAMPLES]),
        "qrs_energy_mv2": float(np.sum(qrs_segment ** 2)),
        "qrs_peak_to_peak_mv": float(np.ptp(qrs_segment)),
        "zero_crossing_count": int(np.sum(np.diff(np.signbit(beat)) != 0)),
    }
    features.update(spectral_band_powers(beat, FS))
    return features


def segment_and_extract(record_id, signal, detected_peaks, annotation_samples, annotation_labels, matches):
    rows = []
    peak_to_annotation = {
        match["detected_sample"]: match["annotation_index"] for match in matches
    }

    for peak_index, peak_sample in enumerate(detected_peaks):
        if peak_index == 0 or peak_index == len(detected_peaks) - 1:
            continue

        annotation_index = peak_to_annotation.get(int(peak_sample))
        if annotation_index is None:
            continue

        left = peak_sample - BEFORE_R_SAMPLES
        right = peak_sample + 100
        if left < 0 or right > len(signal):
            continue

        previous_rr = peak_sample - detected_peaks[peak_index - 1]
        next_rr = detected_peaks[peak_index + 1] - peak_sample
        beat = signal[left:right]
        features = extract_beat_features(beat, previous_rr, next_rr)

        row = {
            "record_id": record_id,
            "peak_sample": int(peak_sample),
            "label": annotation_labels[annotation_index],
            "binary_label": 0 if annotation_labels[annotation_index] == "N" else 1,
        }
        row.update(features)
        rows.append(row)

    return rows
