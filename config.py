# config.py

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RANDOM_SEED = 42

# Dateipfade für Ergebnisse
MODEL_STORAGE_PATH = BASE_DIR / "trained_classifiers.pkl"
DETAILED_RESULTS_CSV_PATH = BASE_DIR / "detailed_experiment_results.csv"
VISUALIZATION_DATA_PATH = BASE_DIR / "single_run_for_viz.pkl"

# EXPERIMENT-STEUERUNG
# Ändere diesen Wert für die festgelegten Szenarien
CURRENT_SCENARIO = "LAUFZEIT_PARADOXON" 

# Definition der Szenarien
SCENARIOS = {
    "LAUFZEIT_PARADOXON": {
        "NUM_FLIGHTS_TARGET": 36,
        "NUM_STRINGS": 1000,
        "N_OFFLINE_INSTANCES": 200,
        "NUM_EXPERIMENTS": 10
    },
    "STAERKE_VON_ML": {
        "NUM_FLIGHTS_TARGET": 150,
        "NUM_STRINGS": 8000,
        "N_OFFLINE_INSTANCES": 500,
        "NUM_EXPERIMENTS": 30
    },
    "GROSSES_EXPERIMENT": {
        "NUM_FLIGHTS_TARGET": 250,
        "NUM_STRINGS": 15000,
        "N_OFFLINE_INSTANCES": 500,
        "NUM_EXPERIMENTS": 5
    }
}

# Wähle das aktuelle Szenario aus
_active_scenario = SCENARIOS[CURRENT_SCENARIO]


# KONFIGURATION universe.py

# Netzwerk- und Problemgröße
NUM_HUBS = 5
NUM_SPOKES = 15
NUM_FLIGHTS_TARGET = _active_scenario["NUM_FLIGHTS_TARGET"]
NUM_STRINGS = _active_scenario["NUM_STRINGS"]
MAX_STRING_LENGTH = 8

# Ressourcen & Zeitliche Rahmenbedingungen
AIRCRAFT_BUFFER = 2          # Zusätzliche Flugzeuge
MIN_TURNAROUND_TIME = 30

# Kostenparameter
BASE_CANCELLATION_COST = 5000
BASE_OPERATING_COST_PER_FLIGHT = 1000

# KONFIGURATION offline_phase.py
N_OFFLINE_INSTANCES = _active_scenario["N_OFFLINE_INSTANCES"]
PATTERN_PROBABILITY = 0.8  # Wahrscheinlichkeit für einen "attraktiven" Trainingsfall

# IAD-Bereiche für das künstliche Trainingsmuster
GOLDEN_PATTERN_IAD_ATTRACTIVE = (0, 5)
GOLDEN_PATTERN_IAD_UNATTRACTIVE = (55, 60)
GENERAL_IAD_RANGE = (10, 50)

# Hyperparameter der ML-Modelle
ML_MODELS_CONFIG = {
    "LR": {"max_iter": 5000, "random_state": RANDOM_SEED},
    "RF": {"n_estimators": 50, "random_state": RANDOM_SEED},
    "SVM": {"probability": True, "random_state": RANDOM_SEED},
    "GB": {"n_estimators": 50, "random_state": RANDOM_SEED}
}

# 5. KONFIGURATION online_phase.py
NUM_EXPERIMENTS = _active_scenario["NUM_EXPERIMENTS"]
ONLINE_IAD_RANGE = (0, 60) # (min, max) IAD für die Online-Testfälle

# Heuristik-Parameter
LS1_IAD_THRESHOLD = 15
PRUNING_STRATEGY = "HYBRID"  # "HYBRID" oder "ML_ONLY"

# Schwellenwerte für die Pruning-Strategie
# Wird für das "Aggregate Rating" in beiden Strategien verwendet
PRUNING_THRESHOLD = 0.6
# Werden nur für die "HYBRID"-Strategie verwendet (entspricht phi^h und phi^l)
MIN_FREQUENCY_FOR_FIXING = 0.95
MAX_FREQUENCY_FOR_FIXING = 0.05

# Zu testende Lösungsstrategien
STRATEGIES_TO_RUN = [
    'GS',
    'LS1',
    'LS2',
    'ML-RF',
    'ML-LR',
    'ML-SVM',
    'ML-GB',
]