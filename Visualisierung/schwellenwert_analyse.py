# schwellenwert_analyse.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import joblib

import config
from universe import define_universe
from offline_phase import generate_and_train
from online_phase import evaluate_new_case
from arp_solver import solve_arp

def run_sensitivity_analysis():
    """
    Führt eine Sensitivitätsanalyse durch, indem die ML-Heuristiken
    mit verschiedenen Werten für den PRUNING_THRESHOLD getestet werden.
    """
    # --- 1. SETUP: Lade das Universum und die trainierten Modelle ---
    print("--- SETUP: Lade Universum und trainierte Modelle ---")
    universe = define_universe()
    try:
        all_trained_classifiers = joblib.load(config.MODEL_STORAGE_PATH)
        print(f"Modelle aus '{config.MODEL_STORAGE_PATH}' geladen.")
    except FileNotFoundError:
        print("Keine trainierten Modelle gefunden. Bitte zuerst 'main.py' ausführen.")
        return

    # --- 2. DEFINIERE DIE EXPERIMENTPARAMETER ---
    # Definiere die Schwellenwerte, die wir testen wollen
    thresholds_to_test = np.arange(0.1, 1.0, 0.1) 
    # Anzahl der Testläufe pro Schwellenwert (5 ist ein guter Kompromiss für die Geschwindigkeit)
    num_runs_per_threshold = 5
    ml_strategies = ["ML-LR", "ML-RF", "ML-SVM", "ML-GB"]
    
    all_results = []
    print(f"\n--- Starte Sensitivitätsanalyse für {len(thresholds_to_test)} Schwellenwerte ---")

    # --- 3. FÜHRE DIE EXPERIMENTE AUS ---
    for threshold in tqdm(thresholds_to_test, desc="Teste Schwellenwerte"):
        # Setze den aktuellen Schwellenwert in der Konfiguration
        config.PRUNING_THRESHOLD = threshold
        
        run_results_for_threshold = []
        
        for i in range(num_runs_per_threshold):
            # Erzeuge ein neues, zufälliges Störungsszenario
            test_iads = {f: np.random.randint(0, 60) for f in universe['flight_names']}
            
            # Hole die GS-Kosten als Referenz für diesen Lauf
            gs_cost, _, _ = solve_arp(test_iads, universe['strings'], universe)
            if gs_cost <= 0: continue

            for strategy_name in ml_strategies:
                ml_method = strategy_name.split('-')[1]
                result = evaluate_new_case(universe, all_trained_classifiers, test_iads, ml_method)
                
                if result and result['cost'] > 0:
                    gap = 100 * (result['cost'] - gs_cost) / gs_cost
                    run_results_for_threshold.append({
                        'threshold': round(threshold, 1),
                        'strategy': strategy_name,
                        'runtime': result['runtime'],
                        'gap': gap
                    })
        
        # Berechne den Durchschnitt für diesen Schwellenwert
        if run_results_for_threshold:
            df_threshold = pd.DataFrame(run_results_for_threshold)
            avg_results = df_threshold.groupby('strategy')[['runtime', 'gap']].mean().reset_index()
            avg_results['threshold'] = round(threshold, 1)
            all_results.append(avg_results)

    if not all_results:
        print("Keine Ergebnisse zum Plotten gefunden.")
        return
        
    final_df = pd.concat(all_results)
    
    # --- 4. ERSTELLE DIE VISUALISIERUNG ---
    plot_sensitivity_charts(final_df)


def plot_sensitivity_charts(df):
    """
    Erstellt die zwei Balkendiagramme (Laufzeit und Gap) und speichert sie.
    """
    print("\n--- Erstelle Visualisierung der Ergebnisse ---")
    
    # Setze einen professionellen Stil für die Plots
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 18, "axes.labelsize": 16})

    # Erstelle eine Figur mit zwei untereinander liegenden Subplots
    fig, axes = plt.subplots(2, 1, figsize=(16, 14), sharex=True)
    
    # --- Plot 1: Laufzeit ---
    sns.barplot(data=df, x='threshold', y='runtime', hue='strategy', ax=axes[0])
    axes[0].set_title('Einfluss des Schwellenwerts auf die Laufzeit')
    axes[0].set_ylabel('Durchschnittliche Laufzeit (s)')
    axes[0].legend(title='Strategie')

    # --- Plot 2: Optimalitätslücke ---
    sns.barplot(data=df, x='threshold', y='gap', hue='strategy', ax=axes[1])
    axes[1].set_title('Einfluss des Schwellenwerts auf die Lösungsqualität')
    axes[1].set_ylabel('Durchschnittliche Optimalitätslücke (%)')
    axes[1].set_xlabel('Pruning-Schwellenwert (Φ Threshold)')
    axes[1].get_legend().remove() # Legende nur im oberen Plot anzeigen

    # Speichere die kombinierte Grafik
    output_path = config.BASE_DIR / "plots" / "analyse_4_schwellenwert_sensitivitaet.png"
    output_path.parent.mkdir(exist_ok=True)
    fig.tight_layout(pad=2.0)
    plt.savefig(output_path, dpi=300)
    
    print(f"Diagramm erfolgreich gespeichert unter: {output_path}")


if __name__ == "__main__":
    # Stelle sicher, dass du ein großes Szenario für aussagekräftige Laufzeiten verwendest
    # config.CURRENT_SCENARIO = "B_STAERKE_VON_ML" 
    run_sensitivity_analysis()