# uebersicht_tabelle_erstellen.py

import pandas as pd
import numpy as np
import dataframe_image as dfi
from pathlib import Path

# Importiere deine eigenen Module
import config
from universe import define_universe

def create_overview_table():
    """
    Erstellt eine Übersichtstabelle mit den zentralen Parametern
    des Experiments für das in der config.py gewählte Szenario.
    """
    print(f"--- Erstelle Übersichtstabelle für Szenario: '{config.CURRENT_SCENARIO}' ---")
    
    # 1. Lade das Universum, um dynamische Werte zu erhalten
    universe = define_universe()
    
    # 2. Generiere eine Simulation von IADs, um Statistiken zu berechnen
    iad_min, iad_max = config.ONLINE_IAD_RANGE
    # Wir simulieren 10,000 zufällige Störungen für stabile Statistiken
    simulated_iads = np.random.randint(iad_min, iad_max + 1, size=10000)
    
    # 3. Sammle alle Daten in einem Dictionary
    data = {
        'Parameter': [
            '# Airports',
            '# Aircraft (im Basisplan)',
            '# Flights / Tag (Zielwert)',
            'Planungshorizont (h)',
            'IAD-Statistiken (Ø / Median)',
            'IAD-Quantile (P25 / P75)',
            '# Instanzen (Training)',
            '# Instanzen (Test)'
        ],
        'Wert': [
            len(universe.get('airports', [])),
            len(universe.get('original_plan', {})),
            config.NUM_FLIGHTS_TARGET,
            24,  # Abgeleitet aus der Zeit-Epochen-Logik
            f"{np.mean(simulated_iads):.1f} / {np.median(simulated_iads):.1f} min",
            f"{np.percentile(simulated_iads, 25):.1f} / {np.percentile(simulated_iads, 75):.1f} min",
            config.N_OFFLINE_INSTANCES,
            config.NUM_EXPERIMENTS
        ]
    }
    
    # 4. Erstelle und formatiere den DataFrame
    df = pd.DataFrame(data).set_index('Parameter')
    
    return df

def main():
    """
    Hauptfunktion zum Starten der Tabellenerstellung und zum Speichern.
    """
    # WICHTIG: Wählen Sie hier das Szenario aus, für das die Tabelle erstellt werden soll
    SCENARIO_TO_ANALYZE = "STAERKE_VON_ML" # oder "LAUFZEIT_PARADOXON"

    # Setze die globalen config-Variablen temporär für diesen Skriptlauf
    # Dies stellt sicher, dass define_universe() mit den richtigen Werten arbeitet
    config.CURRENT_SCENARIO = SCENARIO_TO_ANALYZE
    _active_scenario = config.SCENARIOS[config.CURRENT_SCENARIO]
    config.NUM_FLIGHTS_TARGET = _active_scenario["NUM_FLIGHTS_TARGET"]
    config.NUM_STRINGS = _active_scenario["NUM_STRINGS"]
    config.N_OFFLINE_INSTANCES = _active_scenario["N_OFFLINE_INSTANCES"]
    config.NUM_EXPERIMENTS = _active_scenario["NUM_EXPERIMENTS"]
    
    # Erstelle die Tabelle
    overview_table = create_overview_table()

    # --- Text-Ausgabe im Terminal ---
    print("\n" + "="*50)
    print(f"Tabelle: Netzwerk- und Instanzübersicht ({SCENARIO_TO_ANALYZE})")
    print("="*50)
    print(overview_table.to_string())
    
    # --- PNG-Export ---
    output_dir = config.BASE_DIR / "tabellen"
    output_dir.mkdir(exist_ok=True)
    
    print("\n" + "-"*50)
    print("Speichere Tabelle als PNG-Bild...")
    print("-"*50)
    
    output_path = output_dir / f"tabelle_0_netzwerk_uebersicht_{SCENARIO_TO_ANALYZE}.png"
    dfi.export(overview_table, str(output_path))
    print(f"Tabelle als Bild gespeichert unter: {output_path}")

if __name__ == "__main__":
    main()