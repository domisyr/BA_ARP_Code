# visualizer.py

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import numpy as np
from matplotlib.lines import Line2D # Import für die Legende

class SolutionVisualizer:
    """
    Eine Klasse zur Visualisierung der Ergebnisse des ARP-Solvers.
    """
    def __init__(self, universe, solution_details, strategy_name=""):
        self.universe = universe
        self.solution = solution_details
        self.strategy_name = strategy_name
        self.g = self._create_graph()
        self.pos = nx.spring_layout(self.g, seed=42, k=0.9)

    def _create_graph(self):
        g = nx.DiGraph()
        airports = self.universe.get('airports', [])
        for airport in airports:
            g.add_node(airport)
        return g

    def plot_network(self, save_path=None):
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=(18, 14))

        all_flights = self.universe.get('flights', {})
        
        # Kanten für alle, ausgewählte und gestrichene Flüge sammeln
        all_edges = set()
        for flight_data in all_flights.values():
            origin, dest = flight_data.get('origin'), flight_data.get('dest')
            if origin and dest:
                all_edges.add((origin, dest))

        chosen_edges = set()
        chosen_strings_data = self.solution.get('chosen_strings_data', [])
        all_strings_map = self.universe.get('strings', {})
        for item in chosen_strings_data:
            route = all_strings_map.get(item['string'], [])
            for flight_name in route:
                flight_data = all_flights.get(flight_name, {})
                origin, dest = flight_data.get('origin'), flight_data.get('dest')
                if origin and dest:
                    chosen_edges.add((origin, dest))

        cancelled_edges = set()
        cancelled_flights = self.solution.get('cancelled_flights', [])
        for flight_name in cancelled_flights:
            flight_data = all_flights.get(flight_name, {})
            origin, dest = flight_data.get('origin'), flight_data.get('dest')
            if origin and dest:
                cancelled_edges.add((origin, dest))
        
        # Kanten zeichnen
        nx.draw_networkx_edges(self.g, self.pos, edgelist=list(all_edges), alpha=0.1, edge_color='gray', arrows=False, ax=ax)
        nx.draw_networkx_edges(self.g, self.pos, edgelist=list(chosen_edges),
                              edge_color='green', width=2.0, alpha=0.8, arrows=True,
                              arrowstyle='->', ax=ax, connectionstyle='arc3,rad=0.05')
        nx.draw_networkx_edges(self.g, self.pos, edgelist=list(cancelled_edges),
                              edge_color='red', width=1.5, style='dashed', alpha=0.7,
                              arrows=False, ax=ax)

        # Hubs und Spokes farblich
        hubs = self.universe.get('hubs', [])
        spokes = self.universe.get('spokes', [])
        hub_color = 'orange'
        spoke_color = 'skyblue'
        
        node_colors = []
        node_sizes = []
        for node in self.g.nodes():
            if node in hubs:
                node_colors.append(hub_color)
                node_sizes.append(3500) # Hubs etwas größer
            elif node in spokes:
                node_colors.append(spoke_color)
                node_sizes.append(2000) # Spokes etwas kleiner
            else:
                node_colors.append('lightgray') # Fallback
                node_sizes.append(2000)

        # Knoten und Labels zeichnen
        nx.draw_networkx_nodes(self.g, self.pos, node_size=node_sizes, node_color=node_colors, edgecolors='black')
        nx.draw_networkx_labels(self.g, self.pos, font_size=12, font_weight='bold', ax=ax)

        ax.set_title(f'Flugnetzwerk für Strategie: {self.strategy_name}', fontsize=20, pad=20)
        
        legend_handles = [
            Line2D([0], [0], color='green', lw=2, label='Ausgewählte Flüge'),
            Line2D([0], [0], color='red', lw=1.5, ls='--', label='Gestrichene Flüge'),
            Line2D([0], [0], color='gray', lw=1, ls='-', label='Mögliche Flüge'),
            Line2D([0], [0], marker='o', color='w', label='Hub', 
                   markerfacecolor=hub_color, markeredgecolor='black', markersize=15),
            Line2D([0], [0], marker='o', color='w', label='Spoke', 
                   markerfacecolor=spoke_color, markeredgecolor='black', markersize=15)
        ]

        ax.legend(handles=legend_handles, fontsize=14, loc='upper right')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Netzwerk-Plot gespeichert unter: {save_path}")
        else:
            plt.show()
        plt.close(fig)

    def plot_gantt(self, save_path=None):
        """
        Erstellt ein Gantt-Diagramm der gewählten Flug-Strings.
        """
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=(16, 12))

        chosen_strings = sorted(self.solution.get('chosen_strings_data', []), key=lambda x: x['string'])
        all_flights_data = self.universe.get('flights', {})
        
        gantt_data = []
        for item in chosen_strings:
            route = self.universe['strings'][item['string']]
            for flight_name in route:
                flight_info = all_flights_data.get(flight_name)
                if flight_info:
                    gantt_data.append({
                        'String': f"Route {item['string']} ({item['group']})",
                        'Flight': f"{flight_name}\\n({flight_info['origin']} -> {flight_info['dest']})",
                        'Start': flight_info['departure_time'],
                        'End': flight_info['arrival_time']
                    })
        
        if not gantt_data:
            print("Keine Daten für das Gantt-Diagramm vorhanden.")
            plt.close(fig)
            return

        df = pd.DataFrame(gantt_data)
        df['Duration'] = df['End'] - df['Start']
        
        unique_strings = df['String'].unique()
        colors = plt.cm.viridis(np.linspace(0, 1, len(unique_strings)))
        color_map = dict(zip(unique_strings, colors))

        y_labels = sorted(unique_strings, reverse=True)
        y_pos = range(len(y_labels))
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_labels)

        for i, string_name in enumerate(y_labels):
            subset = df[df['String'] == string_name]
            ax.barh(y=i, left=subset['Start'], width=subset['Duration'], 
                    color=color_map[string_name], edgecolor='black', alpha=0.8)
            for _, row in subset.iterrows():
                center = row['Start'] + row['Duration'] / 2
                ax.text(center, i, row['Flight'], ha='center', va='center', color='white', fontsize=9, weight='bold')

        ax.set_xlabel('Zeit (in Minuten seit Mitternacht)', fontsize=14)
        ax.set_ylabel('Ausgewählte Flugrouten (Strings)', fontsize=14)
        ax.set_title(f'Gantt-Diagramm der Flugpläne für: {self.strategy_name}', fontsize=20, pad=20)
        ax.grid(axis='x', linestyle='--', alpha=0.7)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Gantt-Diagramm gespeichert unter: {save_path}")
        else:
            plt.show()
        plt.close(fig)