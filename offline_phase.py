# offline_phase.py

import random
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import precision_score
import joblib
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

from arp_solver import solve_arp
import config

def solve_single_instance_worker(args):
    """
    Worker-Funktion für die parallele Verarbeitung. Löst eine einzelne ARP-Instanz.
    """
    instance_id, universe, current_iads, is_golden_case, golden_fp = args
    _, _, solution_details = solve_arp(current_iads, universe['strings'], universe)
    label_for_golden_fp = 1 if is_golden_case else 0
    
    return current_iads, solution_details['chosen_flight_pairs'], label_for_golden_fp, golden_fp


def generate_and_train(universe):
    """
    Generiert Trainingsdaten durch Simulation, löst sie parallel und trainiert ML-Modelle.
    Speichert Modelle, Präzisionswerte und Frequenzen für die Online-Phase.
    """
    print("Starte Offline-Phase: Training der ML-Modelle (parallel)")
    
    # Trainingsinstanzen vorbereiten
    if not universe['flight_pairs']:
        print("FEHLER: Keine gültigen Flight-Pairs im Universum gefunden. Training wird abgebrochen.")
        return {}
        
    GOLDEN_FP_FOR_PATTERN = random.choice(universe['flight_pairs'])
    print(f"Dynamisch ausgewähltes Golden FP für das Trainingsmuster: {GOLDEN_FP_FOR_PATTERN}")

    tasks_to_solve = []
    for i in range(config.N_OFFLINE_INSTANCES):
        random.seed(config.RANDOM_SEED + i)
        
        iad_min, iad_max = config.GENERAL_IAD_RANGE
        current_iads = {f: random.randint(iad_min, iad_max) for f in universe['flight_names']}
        
        is_attractive_case = random.random() < config.PATTERN_PROBABILITY
        first_flight_of_pattern = GOLDEN_FP_FOR_PATTERN[0]
        
        if is_attractive_case:
            iad_min_attr, iad_max_attr = config.GOLDEN_PATTERN_IAD_ATTRACTIVE
            current_iads[first_flight_of_pattern] = random.randint(iad_min_attr, iad_max_attr)
        else:
            iad_min_unattr, iad_max_unattr = config.GOLDEN_PATTERN_IAD_UNATTRACTIVE
            current_iads[first_flight_of_pattern] = random.randint(iad_min_unattr, iad_max_unattr)
            
        tasks_to_solve.append((i, universe, current_iads, is_attractive_case, GOLDEN_FP_FOR_PATTERN))

    # Instanzen parallel lösen
    num_processes = min(cpu_count(), config.N_OFFLINE_INSTANCES)
    print(f"Starte die Lösung von {config.N_OFFLINE_INSTANCES} Instanzen auf {num_processes} CPU-Kernen...")
    
    with Pool(processes=num_processes) as pool:
        results = list(tqdm(pool.imap(solve_single_instance_worker, tasks_to_solve), total=len(tasks_to_solve)))
    
    # Features und Labels extrahieren
    features = []
    labels = {fp: [] for fp in universe['flight_pairs']}
    for result_item in results:
        iads_result, optimal_fps, label_for_golden, golden_fp_result = result_item
        features.append(list(iads_result.values()))
        
        for fp in universe['flight_pairs']:
            if fp == golden_fp_result:
                labels[fp].append(label_for_golden)
            else:
                labels[fp].append(1 if fp in optimal_fps else 0)

    # ML-Modelle trainieren
    print("\nBeginne ML-Training für mehrere Modelle...")
    X_train = np.array(features)
    
    all_classifiers = {"LR": {}, "RF": {}, "SVM": {}, "GB": {}}
    
    models_to_train = {
        "LR": LogisticRegression(**config.ML_MODELS_CONFIG.get("LR", {})),
        "RF": RandomForestClassifier(**config.ML_MODELS_CONFIG.get("RF", {})),
        "SVM": SVC(**config.ML_MODELS_CONFIG.get("SVM", {})),
        "GB": GradientBoostingClassifier(**config.ML_MODELS_CONFIG.get("GB", {}))
    }

    for fp in tqdm(universe['flight_pairs'], desc="Trainiere Modelle für FPs"):
        y_train = np.array(labels[fp])
        if len(np.unique(y_train)) > 1:
            for model_name, model_instance in models_to_train.items():
                model_instance.fit(X_train, y_train)
                
                y_pred = model_instance.predict(X_train)
                precision = precision_score(y_train, y_pred, zero_division=0)
                
                all_classifiers[model_name][fp] = {
                    'model': model_instance,
                    'precision': precision
                }
            
    # Daten bündeln und speichern
    fp_frequencies = {}
    for fp, y_labels in labels.items():
        if len(y_labels) > 0:
            fp_frequencies[fp] = np.mean(y_labels)

    # Bündle alle Informationen: Modelle, Präzision und Frequenzen
    final_data_to_save = {}
    for model_name, classifiers in all_classifiers.items():
        final_data_to_save[model_name] = {
            'classifiers': classifiers,
            'frequencies': fp_frequencies
        }
            
    joblib.dump(final_data_to_save, config.MODEL_STORAGE_PATH)
    
    num_trained_fps = len(next(iter(all_classifiers.values()), {}))
    print(f"Offline-Phase abgeschlossen. Modelle, Präzisionswerte und Frequenzen für {num_trained_fps} FPs wurden gespeichert.")
    
    return final_data_to_save