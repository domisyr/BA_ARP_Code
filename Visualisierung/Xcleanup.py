# cleanup.py

import os
import shutil

# Ordner und Dateien, die gelöscht werden sollen
TARGETS = ["__pycache__", "plots", "detailed_experiment_results.csv", "single_run_for_viz.pkl", "trained_classifiers.pkl", "tabellen"]

def cleanup():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for target in TARGETS:
        path = os.path.join(base_dir, target)
        if os.path.isdir(path):
            print(f"Lösche Ordner: {path}")
            shutil.rmtree(path, ignore_errors=True)
        elif os.path.isfile(path):
            print(f"Lösche Datei: {path}")
            os.remove(path)

if __name__ == "__main__":
    cleanup()
    print("Aufräumen abgeschlossen")