# universe.py

import random
from collections import defaultdict
import config

def _generate_flights(airports, hubs, num_target):
    flights = {}
    flight_counter = 1
    
    # Sortiere Flughäfen
    sorted_airports = sorted(list(airports))
    
    # Gen Flüge sequenziell, um zeitliche Logik sicherzustellen
    current_time = 360  # Start um 6:00
    
    while len(flights) < num_target:
        origin = random.choice(sorted_airports)
        dest = random.choice(sorted_airports)
        
        if origin == dest:
            continue # Vermeide Flüge zum selben Flughafen

        # logische Zeitabfolge:
        departure_time = current_time + random.randint(0, 15)
        flight_duration = random.randint(60, 180) # Kürzere Flüge für dichtere Pläne
        arrival_time = departure_time + flight_duration
        
        flight_name = f'F{flight_counter}'
        flights[flight_name] = {
            'origin': origin, 'dest': dest,
            'departure_time': departure_time, 'arrival_time': arrival_time
        }
        
        flight_counter += 1
        current_time += 5 # Sorgt für eine stetige zeitliche Streuung

    return flights


def _generate_guaranteed_feasible_plan(flights):
    """
    Diese Funktion ist nun robuster, da der Input-Flugplan logischer ist.
    Sie deckt alle Flüge mit einer minimalen Anzahl an Routen ab.
    """
    # Sortiere Flüge nach Abflugzeit, um die Routenbildung zu erleichtern
    sorted_flights = sorted(flights.keys(), key=lambda f: flights[f]['departure_time'])
    
    flights_to_cover = set(sorted_flights)
    base_strings = {}
    aircraft_needs = defaultdict(int)
    string_counter = 1
    
    while flights_to_cover:
        # Starte eine neue Route immer mit dem frühesten verfügbaren Flug
        start_flight = next(f for f in sorted_flights if f in flights_to_cover)
        
        current_route = [start_flight]
        flights_to_cover.remove(start_flight)
        
        while True:
            last_flight_name = current_route[-1]
            last_flight_data = flights[last_flight_name]
            
            # Finde den bestmöglichen nächsten Flug: frühesten
            possible_next_flights = [
                f_name for f_name in sorted_flights
                if f_name in flights_to_cover and
                   flights[f_name]['origin'] == last_flight_data['dest'] and
                   flights[f_name]['departure_time'] > last_flight_data['arrival_time'] + config.MIN_TURNAROUND_TIME
            ]
            
            if not possible_next_flights:
                break # Keine passenden Anschlussflüge mehr
            
            next_flight = possible_next_flights[0] # Nimm den frühesten
            current_route.append(next_flight)
            flights_to_cover.remove(next_flight)
            
        base_strings[f'Base_S{string_counter}'] = current_route
        string_counter += 1
        aircraft_needs[flights[current_route[0]]['origin']] += 1
        
    return base_strings, aircraft_needs

def define_universe():
    """Erstellt ein Universum, das garantiert lösbar ist und über config.py gesteuert wird."""
    print("Definiere das prozedural generierte Flug-Universum (robuste Version)...")
    
    # Hubs und Spokes definieren
    all_airports = [f"A{i+1}" for i in range(config.NUM_HUBS + config.NUM_SPOKES)]
    hubs = all_airports[:config.NUM_HUBS]
    spokes = all_airports[config.NUM_HUBS:]
    
    flights = _generate_flights(all_airports, hubs, config.NUM_FLIGHTS_TARGET)
    flight_names = list(flights.keys())

    base_strings, aircraft_needs = _generate_guaranteed_feasible_plan(flights)
    print(f"Ein lösbarer Basis-Plan mit {len(base_strings)} Routen wurde erstellt.")

    random_strings = {}
    num_random_strings_to_add = max(0, config.NUM_STRINGS - len(base_strings))
    for i in range(num_random_strings_to_add):
        route_len = random.randint(1, config.MAX_STRING_LENGTH)
        current_route = [random.choice(flight_names)]
        for _ in range(route_len - 1):
            last_flight_name = current_route[-1]
            last_flight_data = flights[last_flight_name]
            possible_continuations = [
                f_name for f_name, f_data in flights.items()
                if f_data['origin'] == last_flight_data['dest']
            ]
            if not possible_continuations:
                break
            current_route.append(random.choice(possible_continuations))
        random_strings[f'Rand_S{i+1}'] = current_route
        
    all_strings = {**base_strings, **random_strings}
    
    aircraft_groups = ['A320', 'E190']
    time_epochs_begin = [t for t in range(360, 781, 60)]
    time_epochs_end = [t for t in range(1080, 1441, 60)]
    
    available_aircraft_at_epoch = defaultdict(int)
    for airport, num_needed in aircraft_needs.items():
        for _ in range(num_needed + config.AIRCRAFT_BUFFER):
            group = random.choice(aircraft_groups)
            for epoch in time_epochs_begin:
                available_aircraft_at_epoch[(airport, group, epoch)] += 1
    
    # finale Dictionary
    universe = {
        "flights": flights,
        "flight_names": flight_names,
        "flight_pairs": [(f1, f2) for f1, d1 in flights.items() for f2, d2 in flights.items() if d1['dest'] == d2['origin']],
        "strings": all_strings,
        "cancellation_costs": {f: config.BASE_CANCELLATION_COST for f in flight_names},
        "base_string_costs": {s: len(r) * config.BASE_OPERATING_COST_PER_FLIGHT for s, r in all_strings.items()},
        "airports": all_airports,
        "aircraft_groups": aircraft_groups,
        "spill_costs": {s: random.randint(100, 1000) * len(r) for s, r in all_strings.items()},
        "string_compatibility": {s: aircraft_groups for s in all_strings},
        "time_epochs_begin": time_epochs_begin,
        "time_epochs_end": time_epochs_end,
        "available_aircraft_at_epoch": available_aircraft_at_epoch,
        "required_aircraft_at_epoch": defaultdict(int),
        "original_plan": {f"AC_{i+1}": {'string': s, 'route': r} for i, (s, r) in enumerate(base_strings.items())},
        "hubs": hubs,
        "spokes": spokes
    }

    print(f"Universum mit {len(all_strings)} Strings und einem Originalplan für {len(base_strings)} Flugzeuge erstellt.")
    return universe