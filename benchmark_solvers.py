# benchmark_solvers.py

from arp_solver import solve_arp
import config

def solve_ls1(iad_vector, universe):
    """
    Löst das ARP mit der Local Search 1 Heuristik
    """
    non_disrupted_aircraft = set()
    for ac, data in universe.get('original_plan', {}).items():
        route = data.get('route', [])
        is_disrupted = any(iad_vector.get(f, 0) >= config.LS1_IAD_THRESHOLD for f in route)
        if not is_disrupted:
            non_disrupted_aircraft.add(ac)

    # Behalte nur die Strings, die zu nicht-gestörten Flugzeugen gehören
    fixed_strings = {
        data['string'] for ac, data in universe.get('original_plan', {}).items()
        if ac in non_disrupted_aircraft
    }
    
    # Erlaube nur diese fixierten Strings im Lösungsraum
    pruned_strings = {s: r for s, r in universe['strings'].items() if s in fixed_strings}
    
    # Ausgabe LS1
    return solve_arp(
        iad_vector,
        allowed_strings=pruned_strings,
        universe=universe,
        strategy_name="LS1"
    )

def solve_ls2(iad_vector, universe):
    """
    Löst das ARP mit der Local Search 2 Heuristik
    """
    disrupted_flights = {f for f, iad in iad_vector.items() if iad >= config.LS1_IAD_THRESHOLD}
    
    # Identifiziere Flughäfen und Zeitfenster, die von Störungen betroffen sind
    affected_locations_times = set()
    for f in disrupted_flights:
        flight_data = universe['flights'].get(f, {})
        affected_locations_times.add((flight_data.get('origin'), flight_data.get('departure_time')))

    aircraft_to_reoptimize = set()
    for ac, data in universe.get('original_plan', {}).items():
        route = data.get('route', [])
        # Prüfe, ob die Route des Flugzeugs "in der Nähe" einer Störung ist
        for f_in_route in route:
            f_data = universe['flights'].get(f_in_route, {})
            if (f_data.get('origin'), f_data.get('departure_time')) in affected_locations_times:
                aircraft_to_reoptimize.add(ac)
                break
    
    # Fixiere die Routen der Flugzeuge, die nicth betroffen sind
    strings_to_fix = {
        data['string'] for ac, data in universe.get('original_plan', {}).items()
        if ac not in aircraft_to_reoptimize
    }
    pruned_strings = {s: r for s, r in universe['strings'].items() if s in strings_to_fix}
    
    # Ausgabe LS2
    return solve_arp(
        iad_vector,
        allowed_strings=pruned_strings,
        universe=universe,
        strategy_name="LS2"
    )