"""Auswertung: Wie stark ist ein trainiertes Netz wirklich?

Lässt ein oder mehrere Netze viele Partien gegen feste Gegner spielen
(Greedy, Minimax "stark" oder ein anderes Netz) und gibt Siegquote mit
Fehlerbalken, Ergebnisse nach Farbe und den Vorsprung aus.

Beispiele:
    python evaluate.py nets/lauf_30k_eps02.npz
    python evaluate.py nets/lauf_a.npz nets/lauf_b.npz --games 400
    python evaluate.py nets/lauf_a.npz --vs nets/lauf_b.npz
    python evaluate.py nets/value_net_n3.npz --n 3 --no-edge
    python evaluate.py nets/lauf.npz:d2 --vs nets/lauf.npz     (mit Suche gegen ohne)

Damit nicht jede Partie gleich verläuft (Netze spielen deterministisch), werden die
ersten Züge zufällig gespielt (--opening). Je zwei Partien haben dieselbe Eröffnung
mit vertauschten Farben, so ist das fair.

Die Partien werden auf mehrere Prozessorkerne verteilt (--workers).
"""

import argparse
import math
import os
import random
import time
from multiprocessing import Pool

from game import Game
from ai import all_moves, greedy_move, minimax_move
from rl import ValueNet, Encoder, choose
from netsearch import search_move


# ---------------------------------------------------------------------------
# Spieler
# ---------------------------------------------------------------------------

def make_player(spec, n, include_edge):
    """Erzeugt eine Funktion (game, rng) -> Zug aus einer Beschreibung:
    'greedy', 'stark', ein Pfad zu einem Netz (.npz), oder Netz mit Suche:
    'pfad.npz:d2' (Suchtiefe 2) bzw. 'pfad.npz:d3b8' (Tiefe 3, Beam 8)."""
    if spec == "greedy":
        return lambda g, rng: greedy_move(g, rng)
    if spec == "stark":
        return lambda g, rng: minimax_move(g, depth=3, beam=20, rng=rng)
    path, _, search = spec.partition(":")
    net = ValueNet.load(path)
    encoder = Encoder(Game(n, include_edge))
    if net.W1.shape[1] != encoder.size:
        raise ValueError(f"{path} passt nicht zu diesem Brett (n={n}, edge={include_edge})")
    if not search:
        return lambda g, rng: choose(g, net, encoder)[0]
    # z.B. "d3b8" -> depth=3, beam=8
    depth, _, beam = search.lstrip("d").partition("b")
    depth, beam = int(depth), int(beam) if beam else 10
    return lambda g, rng: search_move(g, net, encoder, depth=depth, beam=beam)


# ---------------------------------------------------------------------------
# Eine Partie (läuft in einem eigenen Prozess)
# ---------------------------------------------------------------------------

_players = {}   # pro Prozess zwischengespeichert, damit Netze nur einmal geladen werden


def play_one(task):
    """Spielt eine Partie. task = (a, b, n, include_edge, a_is_white, seed, max_moves, opening).
    Rückgabe: Ergebnis aus Sicht von a."""
    a, b, n, include_edge, a_is_white, seed, max_moves, opening = task
    for spec in (a, b):
        key = (spec, n, include_edge)
        if key not in _players:
            _players[key] = make_player(spec, n, include_edge)
    player_a, player_b = _players[(a, n, include_edge)], _players[(b, n, include_edge)]

    rng = random.Random(seed)
    game = Game(n, include_edge)
    a_color = 0 if a_is_white else 1

    # Zufällige Eröffnung: die ersten 'opening' Züge (beide Seiten) sind zufällig
    for _ in range(opening):
        moves = all_moves(game)
        if moves:
            game.make_move(*rng.choice(moves))

    while game.winner is None and game.move_count < max_moves:
        if not all_moves(game):
            game.pass_turn()                      # eingeklemmt: aussetzen
            continue
        mover = player_a if game.current == a_color else player_b
        game.make_move(*mover(game, rng))

    result = {"a_is_white": a_is_white, "length": game.move_count}
    if game.winner is None:
        result["score"] = 0.5                      # Zuglimit erreicht: als Remis gewertet
        result["margin"] = 0
    else:
        a_won = game.winner == a_color
        result["score"] = 1.0 if a_won else 0.0
        # Vorsprung: Wie viele Figuren hatte der Verlierer noch nicht im Ziel?
        loser = 1 - game.winner
        outside = sum(c not in game.targets[loser] for c in game.pieces(loser))
        result["margin"] = outside if a_won else -outside
    return result


# ---------------------------------------------------------------------------
# Auswertung
# ---------------------------------------------------------------------------

def match(a, b, n, include_edge, games, workers, max_moves, opening, seed=12345):
    """a gegen b, je zur Hälfte mit Weiß und Schwarz.
    Partie 2k und 2k+1 haben denselben Seed, also dieselbe Eröffnung, aber vertauschte Farben."""
    tasks = [(a, b, n, include_edge, i % 2 == 0, seed + i // 2, max_moves, opening)
             for i in range(games)]
    results = []
    t0 = time.time()
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(play_one, tasks), 1):
            results.append(r)
            print(f"  {i}/{games} Partien ...", end="\r", flush=True)
    return results, time.time() - t0


def wilson(p, n, z=1.96):
    """95%-Konfidenzintervall für eine Quote (Wilson-Intervall).
    Anders als 'p ± 1.96 * Standardfehler' funktioniert es auch bei 0 % und 100 %."""
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - half, center + half


def summarize(name_a, name_b, results, seconds):
    games = len(results)
    p = sum(r["score"] for r in results) / games
    low, high = wilson(p, games)
    white = [r["score"] for r in results if r["a_is_white"]]
    black = [r["score"] for r in results if not r["a_is_white"]]
    draws = sum(r["score"] == 0.5 for r in results)
    won = [r["margin"] for r in results if r["score"] == 1.0]
    lost = [-r["margin"] for r in results if r["score"] == 0.0]
    avg = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    fmt = lambda x: "–" if math.isnan(x) else f"{x:.1f}"

    print(f"{name_a}  gegen  {name_b}   ({games} Partien, {seconds:.0f} s)")
    print(f"  Siegquote:   {p:6.1%}   (95%-Intervall: {low:.1%} bis {high:.1%})")
    print(f"  als Weiß:    {avg(white):6.1%}   als Schwarz: {avg(black):6.1%}")
    print(f"  Ø Partielänge: {avg([r['length'] for r in results]):.0f} Züge"
          + (f"   ({draws} Partien ohne Sieger)" if draws else ""))
    print(f"  Vorsprung: Bei Siegen hatte der Gegner im Schnitt noch {fmt(avg(won))} Figuren "
          f"außerhalb des Ziels, bei Niederlagen {name_a} selbst {fmt(avg(lost))}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Trainierte Netze auswerten")
    parser.add_argument("nets", nargs="+", help="Netz-Dateien (.npz), die getestet werden")
    parser.add_argument("--vs", nargs="+", default=["greedy", "stark"],
                        help="Gegner: greedy, stark und/oder Netz-Dateien (Standard: greedy stark)")
    parser.add_argument("--games", type=int, default=200, help="Partien pro Paarung")
    parser.add_argument("--n", type=int, default=4, help="Reihen pro Zacke")
    parser.add_argument("--edge", action=argparse.BooleanOptionalAction, default=True,
                        help="5. Reihe mit Figuren (--no-edge: ohne)")
    parser.add_argument("--opening", type=int, default=4,
                        help="Anzahl zufälliger Eröffnungszüge (Standard: 4, also 2 pro Seite)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="Anzahl paralleler Prozesse (Standard: alle Kerne)")
    args = parser.parse_args()

    max_moves = 300 if args.n == 3 else 600
    print(f"Brett n={args.n}, {'mit' if args.edge else 'ohne'} 5. Reihe, "
          f"{args.workers} Prozesse\n")
    for a in args.nets:
        name_a = os.path.basename(a)
        for b in args.vs:
            results, seconds = match(a, b, args.n, args.edge, args.games, args.workers,
                                     max_moves, args.opening)
            summarize(name_a, os.path.basename(b), results, seconds)


if __name__ == "__main__":   # nötig für multiprocessing auf dem Mac
    main()