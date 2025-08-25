import pandas as pd

def create_table():
    """
    Kombiniert die Ergebnis-CSVs
    """
    szenarien_dateien = {
        "Kleines Szenario": "results_small.csv",
        "Mittleres Szenario": "results_medium.csv",
        "Großes Szenario": "results_large.csv"
    }
    
    all_dfs = []
    for szenario, datei in szenarien_dateien.items():
        try:
            df = pd.read_csv(datei)
            df['szenario'] = szenario
            all_dfs.append(df)
        except FileNotFoundError:
            print(f"Warnung: Die Datei '{datei}' für '{szenario}' wurde nicht gefunden. Überspringe...")
            continue
            
    if not all_dfs:
        print("Fehler: Keine Ergebnisdateien gefunden. Bitte führe Schritt 1 aus.")
        return

    combined_df = pd.concat(all_dfs)

    # Durchschnittswrete für die relevanten Metriken
    summary = combined_df.groupby(['szenario', 'strategy'])[['runtime', 'gap']].mean()

    # Erstelle die Pivot-Tabelle für die finale Ansicht
    # Unstack für Spalten
    pivot_table = summary.unstack(level='szenario')
    pivot_table = pivot_table.round(2)

    # Formatiere die Spaltennamen schöner
    pivot_table.columns = ['_'.join(col).strip() for col in pivot_table.columns.values]
    
    print("="*80)
    print("\tSKALIERBARKEITSANALYSE")
    print("="*80)
    print(pivot_table)
    print("\nAlle Werte sind Durchschnittswerte pro Strategie und Szenario.")
    print("="*80)

if __name__ == '__main__':
    create_table()