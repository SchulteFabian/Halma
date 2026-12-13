"""Mehrere Trainingsläufe parallel starten, einer pro Prozessorkern.

Jeder Lauf schreibt seine Ausgabe nach logs/<name>.log und sein Netz nach nets/<name>.npz.
Starten:     python experiments.py
Fortschritt: grep "gegen Greedy" logs/*.log
"""

import os

# Jeder Prozess soll nur einen Kern benutzen (numpy würde sonst evtl. selbst parallelisieren
# und die Läufe würden sich gegenseitig ausbremsen). Muss vor dem Import von numpy passieren.
for var in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import contextlib
from joblib import Parallel, delayed

from rl import train

# Gemeinsame Einstellungen aller Läufe
COMMON = dict(n=4, include_edge=True, episodes=30000,
              lr=0.05, lr_end=0.005, epsilon=0.2)

# Pro Lauf nur das, was vom Standard abweicht
EXPERIMENTS = {
    "base_s1": dict(seed=1),
    "base_s2": dict(seed=2),
    "eps03":   dict(seed=1, epsilon=0.3),
    "eps01":   dict(seed=1, epsilon=0.1),
    "lr01":    dict(seed=1, lr=0.1),
    "lr003":   dict(seed=1, lr=0.03, lr_end=0.003),
    "long":    dict(seed=1, episodes=60000),
}


def run(name, overrides):
    """Ein Trainingslauf; alle Ausgaben landen in logs/<name>.log."""
    config = {**COMMON, **overrides}
    os.makedirs("logs", exist_ok=True)
    os.makedirs("nets", exist_ok=True)
    # buffering=1: nach jeder Zeile in die Datei schreiben, damit man den Fortschritt sieht
    with open(f"logs/{name}.log", "w", buffering=1) as log, contextlib.redirect_stdout(log):
        print(f"{name}: {config}")
        train(**config, save_path=f"nets/{name}.npz")
    return name


if __name__ == "__main__":   # nötig für parallele Prozesse auf dem Mac
    print(f"Starte {len(EXPERIMENTS)} Läufe parallel: {', '.join(EXPERIMENTS)}")
    print('Fortschritt ansehen (zweites Terminal):  grep "gegen Greedy" logs/*.log\n')
    Parallel(n_jobs=len(EXPERIMENTS), verbose=10)(
        delayed(run)(name, cfg) for name, cfg in EXPERIMENTS.items()
    )
    print("\nAlle Läufe fertig. Auswerten z.B. mit:")
    print("  python evaluate.py " + " ".join(f"nets/{n}.npz" for n in EXPERIMENTS) + " --vs greedy --games 400")