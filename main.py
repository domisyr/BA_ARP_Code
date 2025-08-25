# main.py

import pandas as pd
from tqdm import tqdm
import random
import pickle

from universe import define_universe
from offline_phase import generate_and_train
from online_phase import evaluate_new_case
from benchmark_solvers import solve_ls1, solve_ls2
from arp_solver import solve_arp
import config

def main():
    # VORBEREITUNG
    flight_universe = define_universe()
    all_trained_classifiers = generate_and_train(flight_universe)
    
    if not all_trained_classifiers:
        print("Keine Modelle trainiert. Experiment wird abgebrochen.")
        return

    strategies_to_run = config.STRATEGIES_TO_RUN
    results_list = []
    first_run_data_for_viz = {}

    print(f"\n--- Starte finalen Vergleich mit {config.NUM_EXPERIMENTS} Läufen für {len(strategies_to_run)} Strategien ---")

    # EXPERIMENT-DURCHFÜHRUNG
    for i in tqdm(range(config.NUM_EXPERIMENTS), desc="Experimente"):
        iad_min, iad_max = config.ONLINE_IAD_RANGE
        test_iads = {f: random.randint(iad_min, iad_max) for f in flight_universe['flight_names']}
        
        gs_cost, gs_runtime, gs_details = solve_arp(test_iads, flight_universe['strings'], flight_universe)

        if i == 0:
            first_run_data_for_viz['GS'] = {'details': gs_details, 'iads': test_iads}

        for strategy_name in strategies_to_run:
            cost, runtime, details = -1, -1, {}
            
            if strategy_name == 'GS':
                cost, runtime, details = gs_cost, gs_runtime, gs_details
            elif strategy_name == 'LS1':
                cost, runtime, details = solve_ls1(test_iads, flight_universe)
            elif strategy_name == 'LS2':
                cost, runtime, details = solve_ls2(test_iads, flight_universe)
            elif strategy_name.startswith('ML-'):
                ml_method = strategy_name.split('-')[1]
                ml_result = evaluate_new_case(flight_universe, all_trained_classifiers, test_iads, ml_method=ml_method)
                if ml_result:
                    cost = ml_result['cost']
                    runtime = ml_result['runtime']
                    details = ml_result.get('solution_details', {})
            
            gap = ((cost - gs_cost) / gs_cost) * 100 if gs_cost > 0 and cost != -1 else float('nan')
            
            results_list.append({'run': i, 'strategy': strategy_name, 'cost': cost, 'runtime': runtime, 'gap': gap})

            if i == 0 and strategy_name == 'ML-RF':
                first_run_data_for_viz['ML-RF'] = {'details': details, 'iads': test_iads}

    # ERGEBNISSE SPEICHERN
    results_df = pd.DataFrame(results_list)
    results_df.to_csv(config.DETAILED_RESULTS_CSV_PATH, index=False)
    print(f"\nDetaillierte Ergebnisse in '{config.DETAILED_RESULTS_CSV_PATH}' gespeichert.")

    final_data_for_viz = {'universe': flight_universe, 'solutions': first_run_data_for_viz}
    with open(config.VISUALIZATION_DATA_PATH, "wb") as f:
        pickle.dump(final_data_for_viz, f)
    print(f"Daten für Visualisierung in '{config.VISUALIZATION_DATA_PATH}' gespeichert.")

    # ZUSAMMENFASSUNG
    final_summary = results_df.groupby('strategy')[['cost', 'runtime', 'gap']].mean().sort_values(by='gap')
    print("\n\n" + "="*50)
    print("--- FINALE ZUSAMMENFASSUNG (DURCHSCHNITT ÜBER ALLE LÄUFE) ---")
    print("="*50)
    print(final_summary)
    print("\n")

if __name__ == "__main__":
    main()