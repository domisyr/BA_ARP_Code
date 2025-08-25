# tabellen_erstellen.py

import pandas as pd
from pathlib import Path
import dataframe_image as dfi
import config

def create_and_style_comparison_table(df: pd.DataFrame):
    """
    Kombinierte Funktion: Erstellt den DataFrame für die Vergleichstabelle,
    benennt die Spalten korrekt um und wendet dann das finale Styling an.
    """
    # 1. Daten aggregieren und pivotieren
    pivot_df = df.pivot_table(index='run', columns='strategy', values=['runtime', 'gap'])
    avg_row = pivot_df.mean()
    avg_row.name = 'Avg'
    avg_df = pd.DataFrame(avg_row).T
    final_df = pd.concat([pivot_df, avg_df])
    
    # 2. Spalten in die gewünschte Reihenfolge bringen (Runtime und Gap nebeneinander)
    strategies_in_order = config.STRATEGIES_TO_RUN
    new_column_order = []
    for strategy in strategies_in_order:
        if ('runtime', strategy) in final_df.columns: new_column_order.append(('runtime', strategy))
        if ('gap', strategy) in final_df.columns: new_column_order.append(('gap', strategy))
    final_df = final_df[new_column_order]
    
    # 3. DataFrame für die Anzeige vorbereiten und formatieren
    # Wir wenden die Formatierung an und erstellen Strings
    formatted_df = pd.DataFrame(index=final_df.index)
    for col in final_df.columns:
        metric, strategy = col
        if metric == 'runtime':
            formatted_df[col] = final_df[col].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "")
        elif metric == 'gap':
            formatted_df[col] = final_df[col].apply(lambda x: f"{x:.2f} %" if pd.notna(x) else "")

    # 4. Spaltenüberschriften für die finale Darstellung umbenennen
    # Dies ist der entscheidende Schritt, um den Fehler zu beheben.
    formatted_df.columns = pd.MultiIndex.from_tuples(
        [(strategy, "Runtime (s)" if metric == 'runtime' else "Gap (%)") for metric, strategy in formatted_df.columns]
    )
    
    # 5. Jetzt das Styling auf den fertig formatierten DataFrame anwenden
    styler = formatted_df.style
    styler.set_table_styles([
        # Generelle Styles für Header und Zellen
        {'selector': 'th', 'props': [('text-align', 'center'), ('border-bottom', '1px solid black')]},
        {'selector': 'td', 'props': [('text-align', 'center')]},
        # Spezifischer Style für die "Avg"-Zeile (fett und mit oberer Linie)
        {'selector': f'row{len(formatted_df)-1}', 'props': [('border-top', '2px solid black'), ('font-weight', 'bold')]},
    ])

    # Vertikale Linien zwischen den Strategie-Blöcken hinzufügen
    for i in range(1, len(strategies_in_order)):
        strategy_name = strategies_in_order[i]
        styler.set_properties(
            subset=pd.IndexSlice[:, (strategy_name, slice(None))], 
            **{'border-left': '2px solid black'}
        )
    
    styler.index.name = "Inst."
    styler.index = final_df.index.map(lambda x: str(x) if isinstance(x, int) else x)

    return styler, formatted_df # Gib beides zurück: Styler für PNG, DataFrame für Text

def create_summary_table(df: pd.DataFrame):
    """Erstellt die finale Zusammenfassungstabelle."""
    summary_df = df.groupby('strategy')[['runtime', 'gap']].mean().sort_values(by='gap')
    summary_df['runtime'] = summary_df['runtime'].round(4)
    summary_df['gap'] = summary_df['gap'].apply(lambda x: f"{x:.2f} %")
    return summary_df

def save_styler_as_png(styler, path: Path):
    """Speichert ein Styler-Objekt als PNG."""
    try:
        dfi.export(styler, str(path), table_conversion='matplotlib')
        print(f"Gestylte Tabelle als Bild gespeichert unter: {path}")
    except Exception as e:
        print(f"FEHLER beim Speichern der gestylten Tabelle: {e}")

def main():
    """Hauptfunktion zum Laden und Verarbeiten der Ergebnisse."""
    try:
        results_df = pd.read_csv(config.DETAILED_RESULTS_CSV_PATH)
    except FileNotFoundError:
        print(f"FEHLER: Die Ergebnisdatei '{config.DETAILED_RESULTS_CSV_PATH}' wurde nicht gefunden.")
        return

    # --- Tabellen erstellen und stylen ---
    comparison_styler, comparison_df_for_text = create_and_style_comparison_table(results_df)
    summary_table = create_summary_table(results_df)

    # --- Text-Ausgabe im Terminal ---
    print("\n" + "="*80)
    print("Tabelle 1: Detaillierter Vergleich (Text-Vorschau)")
    print("="*80)
    print(comparison_df_for_text.to_string())
    
    print("\n\n" + "="*50)
    print("Tabelle 2: Finale Zusammenfassung")
    print("="*50)
    print(summary_table.to_string())
    
    # --- PNG-Export der gestylten Tabellen ---
    output_dir = config.BASE_DIR / "tabellen"
    output_dir.mkdir(exist_ok=True)
    
    print("\n" + "-"*50)
    print("Speichere Tabellen als PNG-Bilder...")
    print("-"*50)
    save_styler_as_png(comparison_styler, output_dir / "tabelle_1_detailvergleich.png")
    dfi.export(summary_table, str(output_dir / "tabelle_2_zusammenfassung.png"))
    print(f"Tabelle als Bild gespeichert unter: {output_dir / 'tabelle_2_zusammenfassung.png'}")

    print(f"\nAlle Ausgaben wurden im Ordner '{output_dir.resolve()}' gespeichert.")

if __name__ == "__main__":
    main()