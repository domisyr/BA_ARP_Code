# online_phase.py

import numpy as np
from arp_solver import solve_arp
import config

def _calculate_ratings(trained_classifiers, iad_feature_vector):
    """Berechnet das 'Aggregate Rating' für jedes Flight-Pair."""
    aggregate_ratings = {}
    for fp, classifier_info in trained_classifiers.items():
        model = classifier_info.get('model')
        precision = classifier_info.get('precision', 0)
        
        if not model:
            continue
            
        # Wahrscheinlichkeit, dass das FP Teil der optimalen Lösung ist Klasse 1
        probability = model.predict_proba(iad_feature_vector)[0][1]
        
        # Das Rating ist das Produkt aus der allgemeinen Präzision und der aktuellen Wahrscheinlichkeit
        rating = precision * probability
        aggregate_ratings[fp] = rating
    return aggregate_ratings

def _get_frequent_fps(fp_frequencies):
    """Identifiziert extrem häufige FPs basierend auf den Trainingsdaten."""
    frequent_fps = set()
    for fp, freq in fp_frequencies.items():
        if freq >= config.MIN_FREQUENCY_FOR_FIXING:
            frequent_fps.add(fp)
    return frequent_fps

def _prune_strings(initial_strings, fixed_fps):
    """Entfernt alle Strings, die den Regeln der fixierten FPs widersprechen."""
    if not fixed_fps:
        return initial_strings

    strings_to_remove = set()
    for s_name, route in initial_strings.items():
        for f1, f2 in fixed_fps:
            # Regel 1: Wenn einer der Flüge im String ist, muss der andere auch drin sein.
            if (f1 in route) != (f2 in route):
                strings_to_remove.add(s_name)
                break
            # Regel2: Wenn beide Flüge drin sind, müssen sie direkt aufeinander folgen.
            elif f1 in route and f2 in route:
                try:
                    idx1 = route.index(f1)
                    if not (len(route) > idx1 + 1 and route[idx1 + 1] == f2):
                        strings_to_remove.add(s_name)
                        break
                except ValueError:
                    # zur Sicherheit
                    pass
    
    # Erstelle eine Kopie und entferne die identifizierten Strings
    pruned_strings = initial_strings.copy()
    for s_name in strings_to_remove:
        del pruned_strings[s_name]
        
    return pruned_strings

def evaluate_new_case(universe, all_trained_classifiers, test_iads, ml_method="RF"):
    """
    Online-Testfall mit einer konfigurierbaren Pruning-Strategie.
    """
    classifier_data = all_trained_classifiers.get(ml_method, {})
    if not classifier_data:
        print(f"Warnung: Keine trainierten Modelle für Methode '{ml_method}' gefunden.")
        return None

    # Vorhersagen treffen
    iad_feature_vector = np.array(list(test_iads.values())).reshape(1, -1)
    aggregate_ratings = _calculate_ratings(classifier_data.get('classifiers', {}), iad_feature_vector)

    # FPs zur Fixierung auswählen
    fixed_fps = set()
    if config.PRUNING_STRATEGY == "HYBRID":
        # Strategie 1: Zuerst Frequenz-basierte FPs fixieren
        fp_frequencies = classifier_data.get('frequencies', {})
        fixed_fps.update(_get_frequent_fps(fp_frequencies))
        # Dann ML-basierte FPs hinzufügen, die den Schwellenwert überschreiten
        fixed_fps.update({fp for fp, rating in aggregate_ratings.items() if rating >= config.PRUNING_THRESHOLD})
    
    elif config.PRUNING_STRATEGY == "ML_ONLY":
        # Strategie 2: Nur ML-basierte FPs fixieren
        fixed_fps.update({fp for fp, rating in aggregate_ratings.items() if rating >= config.PRUNING_THRESHOLD})
        
    else:
        print(f"Warnung: Unbekannte PRUNING_STRATEGY '{config.PRUNING_STRATEGY}'. Führe keine Pruning durch.")

    # Lösungsraum reduzieren
    pruned_strings = _prune_strings(universe['strings'], fixed_fps)

    # Reduziertes Problem lösen
    pruned_cost, pruned_runtime, solution_details = solve_arp(
        test_iads,
        pruned_strings,
        universe,
        strategy_name=f"ML-{ml_method}"
    )

    return {
        'cost': pruned_cost,
        'runtime': pruned_runtime,
        'strings_before_pruning': len(universe['strings']),
        'strings_after_pruning': len(pruned_strings),
        'num_fixed_fps': len(fixed_fps),
    }