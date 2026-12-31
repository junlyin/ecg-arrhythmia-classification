from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data" / "mitdb"
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

FS = 360
LOWCUT_HZ = 0.5
HIGHCUT_HZ = 40.0
QRS_LOWCUT_HZ = 5.0
QRS_HIGHCUT_HZ = 15.0

BEFORE_R_SAMPLES = 99
AFTER_R_SAMPLES = 100
BEAT_WINDOW_SAMPLES = BEFORE_R_SAMPLES + AFTER_R_SAMPLES
MIN_RR_SAMPLES = int(0.20 * FS)
ANNOTATION_MATCH_TOLERANCE_SAMPLES = int(0.10 * FS)

RANDOM_STATE = 42
RF_N_ESTIMATORS = 300

AAMI_MAP = {
    "N": ["N", "L", "R", "e", "j"],
    "S": ["A", "a", "J", "S"],
    "V": ["V", "E"],
    "F": ["F"],
}
CLASS_ORDER = ["N", "S", "V", "F"]
CLASS_NAMES_CN = {
    "N": "正常搏动",
    "S": "室上性异位搏动",
    "V": "室性异位搏动",
    "F": "融合搏动",
}

DS1_RECORDS = [
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
    "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
    "223", "230",
]

DS2_RECORDS = [
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
    "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
    "233", "234",
]

EXCLUDED_PACED_RECORDS = ["102", "104", "107", "217"]
