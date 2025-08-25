# ergebnisse_auswerten.py

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import config
import pickle
from visualizer import SolutionVisualizer

def use_paper_style():
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({"figure.figsize": (12, 8), "figure.dpi": 100, "savefig.dpi": 300, "font.size": 14, "axes.titlesize": 18, "axes.labelsize": 16, "legend.fontsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.grid": True, "grid.linestyle": ":", "grid.alpha": 0.6})

def ensure_out_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path

def savefig(fig: plt.Figure, out_dir: Path, name: str):
    fig.tight_layout(pad=1.5)
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight")
    print(f"Grafik '{name}.png' gespeichert.")

def plot_tradeoff(summary_df, out_dir):
    fig, ax = plt.subplots()
    plot_data = summary_df.drop(index='GS', errors='ignore')
    sns.scatterplot(data=plot_data, x='runtime', y='gap', hue=plot_data.index, s=200, alpha=0.8, edgecolor='black', ax=ax)
    for strategy in plot_data.index:
        ax.text(plot_data.loc[strategy, 'runtime'] * 1.05, plot_data.loc[strategy, 'gap'], strategy, fontsize=12, verticalalignment='center')
    ax.axhline(0, color='red', linestyle='--', linewidth=1.5, label='Optimale Lösung (GS)')
    ax.set_title('Kompromiss: Lösungsqualität vs. Laufzeit')
    ax.set_xlabel('Durchschnittliche Laufzeit (s) [log-Skala]')
    ax.set_ylabel('Durchschnittliche Optimalitätslücke (%)')
    ax.set_xscale('log')
    ax.legend(title="Strategien", loc="best")
    savefig(fig, out_dir, "vergleich_1_tradeoff")
    plt.close(fig)

def plot_distributions(df, out_dir):
    order_gap = df[df['strategy'] != 'GS'].groupby('strategy')['gap'].median().sort_values().index
    order_runtime = df.groupby('strategy')['runtime'].median().sort_values().index
    fig, ax = plt.subplots()
    sns.boxplot(data=df[df['strategy'] != 'GS'], x='strategy', y='gap', order=order_gap, ax=ax, showfliers=False)
    ax.set_title('Verteilung und Stabilität der Lösungsqualität')
    ax.set_xlabel('Strategie')
    ax.set_ylabel('Optimalitätslücke (%)')
    ax.tick_params(axis='x', rotation=45)
    savefig(fig, out_dir, "vergleich_2_gap_verteilung")
    plt.close(fig)
    fig, ax = plt.subplots()
    sns.boxplot(data=df, x='strategy', y='runtime', order=order_runtime, ax=ax, showfliers=False)
    ax.set_title('Verteilung und Stabilität der Laufzeit')
    ax.set_xlabel('Strategie')
    ax.set_ylabel('Laufzeit (s)')
    ax.tick_params(axis='x', rotation=45)
    savefig(fig, out_dir, "vergleich_3_laufzeit_verteilung")
    plt.close(fig)

def create_detailed_visuals_from_pickle(pickle_path, out_dir):
    print("\n" + "-"*50)
    print(f"Erstelle Detail-Visualisierungen aus: {pickle_path.name}")
    if not pickle_path.exists():
        print(f"WARNUNG: '{pickle_path}' nicht gefunden. Überspringe Detail-Plots.")
        return
    try:
        with open(pickle_path, "rb") as f:
            loaded_data = pickle.load(f)
    except Exception as e:
        print(f"FEHLER: Konnte die Pickle-Datei nicht laden. Grund: {e}")
        return
    universe = loaded_data.get('universe')
    solutions = loaded_data.get('solutions', {})
    if not universe or not solutions:
        print("FEHLER: Die Pickle-Datei hat eine ungültige Struktur. 'universe' oder 'solutions' fehlt.")
        return
    for strategy_name, solution_data in solutions.items():
        print(f"-> Visualisiere Lösung für Strategie: {strategy_name}")
        if 'details' in solution_data:
            visualizer = SolutionVisualizer(universe=universe, solution_details=solution_data['details'], strategy_name=strategy_name)
            visualizer.plot_network(save_path=out_dir / f"detail_{strategy_name}_netzwerk.png")
            visualizer.plot_gantt(save_path=out_dir / f"detail_{strategy_name}_gantt.png")
        else:
            print(f"  WARNUNG: Unvollständige Daten für '{strategy_name}'. Überspringe.")
    print("-" * 50)

def main():
    parser = argparse.ArgumentParser(description="Führt die finale Auswertung durch.")
    parser.add_argument("--csv", default=config.DETAILED_RESULTS_CSV_PATH, help="Pfad zur CSV-Ergebnisdatei.")
    parser.add_argument("--pickle", default=config.VISUALIZATION_DATA_PATH, help="Pfad zur Pickle-Datei für Detail-Plots.")
    parser.add_argument("--out", default=Path(config.BASE_DIR) / "plots", help="Ausgabeordner für alle Grafiken.")
    args = parser.parse_args()
    out_dir = ensure_out_dir(Path(args.out))
    use_paper_style()
    print("\n" + "="*50)
    print("TEIL 1: Statistische Auswertung aller Läufe")
    print("="*50)
    try:
        df = pd.read_csv(args.csv)
        summary = df.groupby('strategy')[['runtime', 'gap']].mean()
        print("Finale Zusammenfassung (Durchschnittswerte):")
        print(summary)
        print("\nErstelle statistische Vergleichs-Plots...")
        plot_tradeoff(summary, out_dir)
        plot_distributions(df, out_dir)
    except FileNotFoundError:
        print(f"FEHLER: CSV-Datei '{args.csv}' nicht gefunden. Überspringe statistische Auswertung.")
    except Exception as e:
        print(f"Ein Fehler ist bei der statistischen Auswertung aufgetreten: {e}")
    create_detailed_visuals_from_pickle(Path(args.pickle), out_dir)
    print(f"\nAuswertung abgeschlossen. Alle Ergebnisse im Ordner '{out_dir.resolve()}' gespeichert.")

if __name__ == "__main__":
    main()