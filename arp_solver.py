# arp_solver.py

import gurobipy as gp
from gurobipy import GRB
import time

def solve_arp(iad_vector, allowed_strings, universe, is_verbose=False, strategy_name="Unknown"):
    """
    Löst das ARP
    """
    start_time = time.time()
    
    # 1. Kosten für jede mögliche Zuweisung (Flugzeuggruppe, String) berechnen
    string_costs = {}
    for group in universe['aircraft_groups']:
        for s_name, route in allowed_strings.items():
            # Sicherstellen, dass die Kombination aus Gruppe und String kompatibel ist
            if s_name in universe['string_compatibility'] and group in universe['string_compatibility'][s_name]:
                delay_cost = sum(iad_vector.get(f, 0) for f in route) * 100  # Beispiel-Kostenfaktor
                total_cost = (universe['base_string_costs'].get(s_name, 0) + 
                              delay_cost + 
                              universe['spill_costs'].get(s_name, 0))
                string_costs[(group, s_name)] = total_cost

    # 1.5. Relevante Strings für Zeit-Constraints vorab berechnen
    avail_strings_per_epoch = {
        (p, g, t): [
            (gr, s) for (gr, s) in string_costs.keys()
            if gr == g and
               universe['flights'][allowed_strings[s][0]]['origin'] == p and
               # Abflug vor dem Ende der Epoche
               universe['flights'][allowed_strings[s][0]]['departure_time'] < t
        ]
        for p in universe['airports']
        for g in universe['aircraft_groups']
        for t in universe['time_epochs_begin']
    }
    
    balance_strings_per_epoch = {
        (p, g, t): [
            (gr, s) for (gr, s) in string_costs.keys()
            if gr == g and
               universe['flights'][allowed_strings[s][-1]]['dest'] == p and
               # Ankunft vor dem Ende der Epoche
               universe['flights'][allowed_strings[s][-1]]['arrival_time'] < t
        ]
        for p in universe['airports']
        for g in universe['aircraft_groups']
        for t in universe['time_epochs_end']
    }

    # 2. Gurobi-Modell aufbauen
    m = gp.Model(f"ARP_{strategy_name}")
    if not is_verbose:
        m.setParam('OutputFlag', 0)

    # 3. Entscheidungsvariablen definieren
    y = m.addVars(universe['flight_names'], vtype=GRB.BINARY, name="cancel")
    x = m.addVars(string_costs.keys(), vtype=GRB.BINARY, name="assign")

    # 4. Zielfunktion definieren
    cancellation_total = gp.quicksum(universe['cancellation_costs'][f] * y[f] for f in universe['flight_names'])
    assignment_total = gp.quicksum(string_costs[g_s] * x[g_s] for g_s in string_costs.keys())
    m.setObjective(cancellation_total + assignment_total, GRB.MINIMIZE)

    # 5. Nebenbedingungen hinzufügen
    
    # Cover-Constraint
    for f in universe['flight_names']:
        m.addConstr(
            gp.quicksum(x[g, s] for g, s in string_costs.keys() if f in allowed_strings[s]) + y[f] == 1,
            name=f"cover_{f}"
        )

    # Availability-Constraint
    for (p, g, t), relevant_strings in avail_strings_per_epoch.items():
        available_count = universe['available_aircraft_at_epoch'].get((p, g, t), 0)
        m.addConstr(gp.quicksum(x[gs] for gs in relevant_strings) <= available_count, name=f"avail_{p}_{g}_{t}")
    
    # Flow-Balance-Constraint
    for (p, g, t), relevant_strings in balance_strings_per_epoch.items():
        required_count = universe['required_aircraft_at_epoch'].get((p, g, t), 0)
        m.addConstr(gp.quicksum(x[gs] for gs in relevant_strings) >= required_count, name=f"balance_{p}_{g}_{t}")

    # 6. Modell optimieren
    m.optimize()

    # 7. Ergebnisse extrahieren
    solution_cost = -1
    runtime = time.time() - start_time
    solution_details = {
        'chosen_strings_data': [],
        'cancelled_flights': [],
        'chosen_flight_pairs': set(),
        'status': f'terminated_with_status_{m.status}'
    }

    if m.status == GRB.INFEASIBLE:
        print(f"!!! Modell '{strategy_name}' ist unlösbar. Führe IIS aus...")
        m.computeIIS()
        m.write("model_iis.ilp")
        print("Widersprüchliche Regeln in 'model_iis.ilp' gespeichert.")
        solution_details['status'] = 'infeasible'
                
    elif m.status == GRB.OPTIMAL:
        solution_details['status'] = 'optimal'
        solution_cost = m.ObjVal
        
        for (g, s_name), var in x.items():
            if var.X > 0.5:
                route = allowed_strings[s_name]
                cost = string_costs.get((g, s_name), 0)
                solution_details['chosen_strings_data'].append({
                    'string': s_name, 
                    'group': g, 
                    'cost': cost
                })
                # Flug-Paare für die Analyse extrahieren
                for i in range(len(route) - 1):
                    solution_details['chosen_flight_pairs'].add((route[i], route[i+1]))
        
        for f_name, var in y.items():
            if var.X > 0.5:
                solution_details['cancelled_flights'].append(f_name)

    return solution_cost, runtime, solution_details