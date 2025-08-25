# laufzeitlimit_analyse.py

import pandas as pd
from pathlib import Path
import dataframe_image as dfi
import config

def analyze_with_runtime_limits(df: pd.DataFrame):
    runtime_limits = [30, 60, 120]  # Zeitlimits
    
    # GS-Kosten für jeden Lauf, um den Gap zu berechnen
    gs_costs = df[df['strategy'] == 'GS'].set_index('run')['cost']
    
    all_limit_results = []

    for limit in runtime_limits:
        limit_df = df.copy()
        
        # Jede Lösung, die das Zeitlimit überschreitet, wird als "ungültig" markiert (Kosten -> unendlich)
        limit_df.loc[limit_df['runtime'] > limit, 'cost'] = float('inf')
        
        # Berechne den Gap für diesen Lauf mit den möglicherweise ungültigen Kosten
        # map() stellt sicher, dass jedem Lauf die korrekten GS-Kosten zugeordnet werden
        limit_df['gs_cost'] = limit_df['run'].map(gs_costs)
        
        # Berechne den Gap nur für valide Lösungen
        valid_mask = (limit_df['cost'] != float('inf')) & (limit_df['gs_cost'] > 0)
        limit_df.loc[valid_mask, 'gap_at_limit'] = 100 * (limit_df.loc[valid_mask, 'cost'] - limit_df.loc[valid_mask, 'gs_cost']) / limit_df.loc[valid_mask, 'gs_cost']
        
        # Berechne den Durchschnitts-Gap pro Strategie für dieses Zeitlimit
        avg_gap_at_limit = limit_df.groupby('strategy')['gap_at_limit'].mean().rename(f"{limit}s_gap_%")
        all_limit_results.append(avg_gap_at_limit)

    final_table = pd.concat(all_limit_results, axis=1)
    
    # Formatierung
    final_table = final_table.round(2)
    final_table.index.name = "Strategie"
    
    return final_table

def main():
    try:
        results_df = pd.read_csv(config.DETAILED_RESULTS_CSV_PATH)
    except FileNotFoundError:
        print(f"FEHLER: Die Ergebnisdatei '{config.DETAILED_RESULTS_CSV_PATH}' wurde nicht gefunden.")
        print("Bitte führen Sie zuerst 'main.py' mit einem großen Szenario aus.")
        return

    runtime_limit_table = analyze_with_runtime_limits(results_df)

    print("\n" + "="*80)
    print("Tabelle: Durchschnittlicher Optimality Gap bei verschiedenen Zeitlimits")
    print("="*80)
    print(runtime_limit_table.to_string())
    
    # png
    output_dir = config.BASE_DIR / "tabellen"
    output_dir.mkdir(exist_ok=True)
    
    print("\n" + "-"*50)
    print("Speichere Tabelle als PNG-Bild...")
    print("-"*50)
    dfi.export(runtime_limit_table, str(output_dir / "tabelle_3_laufzeitlimits.png"))
    print(f"Tabelle als Bild gespeichert unter: {output_dir / 'tabelle_3_laufzeitlimits.png'}")

if __name__ == "__main__":
    main()