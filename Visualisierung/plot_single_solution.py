import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

def plot_gantt_chart():
    """
    Visualisiert und vergleicht die Flugpläne der GS- und ML-RF-Lösung 
    für einen einzelnen Testfall als vereinfachtes Gantt-Diagramm.
    """
    try:
        with open("single_run_for_viz.pkl", "rb") as f:
            viz_data = pickle.load(f)
    except FileNotFoundError:
        print("Fehler: Die Datei 'single_run_for_viz.pkl' wurde nicht gefunden.")
        print("Bitte führe zuerst das 'main.py' Skript aus.")
        return
        
    universe = viz_data['universe']
    solutions = viz_data['solutions']

    # Erstelle eine Figur mit zwei Unterplots (einer für GS, einer für ML-RF)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12), sharex=True)
    fig.suptitle('Visueller Vergleich der Lösungen für einen Testfall', fontsize=20)

    # Plot 1: Ground Solution (GS)
    plot_single_plan(ax1, 'Ground Solution (Optimal)', solutions['GS']['details'], universe)
    
    # Plot 2: ML-basierte Lösung (ML-RF)
    plot_single_plan(ax2, 'ML-Pruning Lösung (ML-RF)', solutions['ML-RF']['details'], universe)

    # Layout anpassen
    plt.xlabel('Zeit (in Minuten seit Mitternacht)', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96]) # Platz für den Haupttitel lassen
    
    print("Diagramm 'solution_comparison.png' wird gespeichert...")
    plt.savefig("solution_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()

def plot_single_plan(ax, title, solution_details, universe):
    """Hilfsfunktion zum Zeichnen eines einzelnen Flugplans."""
    chosen_strings = solution_details.get('chosen_strings_data', [])
    cancelled_flights = solution_details.get('cancelled_flights', [])
    
    # Y-Achse repräsentiert die Flugzeuge/Routen
    y_ticks = []
    y_labels = []

    for i, string_data in enumerate(chosen_strings):
        y_pos = i + 1
        y_ticks.append(y_pos)
        y_labels.append(f"AC {i+1}")
        
        route = universe['strings'][string_data['string']]
        
        for flight_name in route:
            flight_info = universe['flights'][flight_name]
            start = flight_info['departure_time']
            duration = flight_info['arrival_time'] - start
            
            # Zeichne den Flug als horizontalen Balken
            ax.barh(y_pos, duration, left=start, height=0.6, 
                    edgecolor='black', color='skyblue', alpha=0.7)
            
            # Füge den Flugnamen in den Balken ein
            ax.text(start + duration/2, y_pos, flight_name, 
                    ha='center', va='center', color='black', fontsize=9)

    # Diagramm konfigurieren
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels)
    ax.set_ylabel('Flugzeug-Route', fontsize=12)
    ax.grid(axis='x', linestyle='--', alpha=0.6)
    
    # Titel mit Anzahl der gestrichenen Flüge
    cancelled_text = f" | Gestrichene Flüge: {len(cancelled_flights)}"
    ax.set_title(title + cancelled_text, fontsize=16, loc='left')
    
    # Legende hinzufügen
    flight_patch = mpatches.Patch(color='skyblue', label='Geplanter Flug')
    ax.legend(handles=[flight_patch], loc='lower right')

if __name__ == '__main__':
    plot_gantt_chart()