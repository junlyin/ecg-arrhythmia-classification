import numpy as np
import neurokit2 as nk
from scipy.signal import butter, sosfiltfilt

from config import (
    ANNOTATION_MATCH_TOLERANCE_SAMPLES,
    HIGHCUT_HZ,
    LOWCUT_HZ,
    QRS_HIGHCUT_HZ,
    QRS_LOWCUT_HZ,
)


def bandpass_filter(signal, lowcut_hz, highcut_hz, fs, order=4):
    nyquist = fs / 2.0
    sos = butter(
        order,
        [lowcut_hz / nyquist, highcut_hz / nyquist],
        btype="bandpass",
        output="sos",
    )
    return sosfiltfilt(sos, signal)


def preprocess_ecg(signal, fs):
    filtered = bandpass_filter(signal, LOWCUT_HZ, HIGHCUT_HZ, fs, order=4)
    qrs_band = bandpass_filter(filtered, QRS_LOWCUT_HZ, QRS_HIGHCUT_HZ, fs, order=3)

    derivative = np.gradient(qrs_band)
    squared = derivative ** 2
    window_samples = int(0.15 * fs)
    integration_window = np.ones(window_samples) / window_samples
    integrated = np.convolve(squared, integration_window, mode="same")

    return filtered, {
        "qrs_band": qrs_band,
        "derivative": derivative,
        "squared": squared,
        "integrated": integrated,
    }


def pan_tompkins_detect(filtered_signal, fs):
    _, detection_info = nk.ecg_peaks(
        filtered_signal,
        sampling_rate=fs,
        method="pantompkins",
    )
    detected = np.asarray(detection_info["ECG_R_Peaks"], dtype=int)

    refined = []
    search_half_width = int(0.08 * fs)
    for peak in detected:
        left = max(0, peak - search_half_width)
        right = min(len(filtered_signal), peak + search_half_width + 1)
        local_segment = filtered_signal[left:right]
        local_peak = left + int(np.argmax(np.abs(local_segment)))
        refined.append(local_peak)

    return np.asarray(refined, dtype=int)


def match_detected_to_annotations(detected_peaks, annotation_samples):
    matches = []
    used_annotations = set()

    for detected_peak in detected_peaks:
        distances = np.abs(annotation_samples - detected_peak)
        candidate_order = np.argsort(distances)

        for annotation_index in candidate_order:
            annotation_index = int(annotation_index)
            if annotation_index in used_annotations:
                continue
            if distances[annotation_index] <= ANNOTATION_MATCH_TOLERANCE_SAMPLES:
                used_annotations.add(annotation_index)
                matches.append(
                    {
                        "detected_sample": int(detected_peak),
                        "annotation_sample": int(annotation_samples[annotation_index]),
                        "annotation_index": annotation_index,
                    }
                )
            break

    matched_annotation_indices = used_annotations
    return matches, matched_annotation_indices
