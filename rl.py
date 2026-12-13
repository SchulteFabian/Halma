"""Reinforcement Learning für Sternhalma: TD-Learning mit Self-Play (wie TD-Gammon)."""

import argparse
import random
import time

import numpy as np

from game import Game
from ai import all_moves, greedy_move, remaining, distance, target_tip


# ---------------------------------------------------------------------------
# 1. Stellung -> Zahlenvektor
# ---------------------------------------------------------------------------

class Encoder:
    """Übersetzt eine Stellung in einen Vektor, immer aus Sicht eines Spielers.

    Teil 1, für jedes Feld zwei Einträge: 'eigene Figur?' und 'gegnerische Figur?'.
    Spieler 1 sieht das Brett um 180° gedreht (c -> -c). Dadurch sieht für
    beide Spieler die Welt gleich aus: Start unten, Ziel oben. So kann ein
    einziges Netz für beide Seiten lernen.

    Teil 2, sechs zusammenfassende Merkmale (je 3 für mich und den Gegner):
    Summe der Abstände zum Ziel, Abstand der hintersten Figur, Figuren im Ziel.
    Das Netz könnte sich diese Größen theoretisch selbst aus Teil 1 herleiten,
    braucht dafür aber sehr viel mehr Training. Vorgerechnet lernt es viel schneller.
    """

    N_FEATURES = 6

    def __init__(self, game):
        cells = game.cells
        self.n_cells = len(cells)
        self.size = 2 * self.n_cells + self.N_FEATURES
        self.max_dist = 4 * game.n                   # größter möglicher Abstand auf dem Brett
        self.n_pieces = len(game.pieces(0))

        # Feldnummern aus Sicht beider Spieler. Spieler 1 sieht das Brett gedreht (c -> -c).
        index = {c: i for i, c in enumerate(cells)}
        self.index = [index, {c: index[(-c[0], -c[1], -c[2])] for c in cells}]

        # Tabellen, einmal vorab berechnet (das spart beim Training sehr viel Zeit).
        # In der gedrehten Sicht hat "ich" immer das Ziel von Spieler 0, "der Gegner" das von Spieler 1.
        tips = [target_tip(game, 0), target_tip(game, 1)]
        self.dist = [np.array([distance(c, tips[p]) for c in cells]) for p in (0, 1)]
        self.in_target = [np.array([c in game.targets[p] for c in cells]) for p in (0, 1)]

    def encode(self, game, player):
        x = np.zeros(self.size)
        index = self.index[player]

        # Teil 1: Belegung der Felder
        mine = [index[c] for c, owner in game.occ.items() if owner == player]
        theirs = [index[c] for c, owner in game.occ.items() if owner != player]
        x[mine] = 1.0
        x[[self.n_cells + i for i in theirs]] = 1.0

        # Teil 2: Merkmale, auf ungefähr [0, 1] skaliert (k = 0: ich, k = 1: Gegner)
        base = 2 * self.n_cells
        for k, idx in enumerate((mine, theirs)):
            d = self.dist[k][idx]
            x[base + 3 * k] = d.sum() / (self.n_pieces * self.max_dist)
            x[base + 3 * k + 1] = d.max() / self.max_dist
            x[base + 3 * k + 2] = self.in_target[k][idx].sum() / self.n_pieces
        return x

    def encode_afterstates(self, game, moves):
        """Wie encode() für die Stellung nach jedem Zug in 'moves', aber viel schneller.

        Statt jeden Zug auszuführen und die ganze Stellung neu zu kodieren, kodieren wir
        die aktuelle Stellung einmal und ändern pro Zug nur, was sich ändert: zwei Feld-
        einträge (Start wird frei, Ziel wird besetzt) und die drei eigenen Merkmale.
        """
        player = game.current
        index = self.index[player]
        base = self.encode(game, player)
        X = np.tile(base, (len(moves), 1))           # eine Kopie pro Zug

        starts = np.array([index[s] for s, _ in moves], dtype=int)
        dests = np.array([index[d] for _, d in moves], dtype=int)
        rows = np.arange(len(moves))
        X[rows, starts] = 0.0
        X[rows, dests] = 1.0

        # Eigene Merkmale anpassen
        mine = np.array([index[c] for c, owner in game.occ.items() if owner == player])
        dist, in_t = self.dist[0], self.in_target[0]
        f = 2 * self.n_cells
        X[:, f] += (dist[dests] - dist[starts]) / (self.n_pieces * self.max_dist)
        X[:, f + 2] += (in_t[dests].astype(float) - in_t[starts]) / self.n_pieces

        # Maximum: das größte Maximum der übrigen Figuren, dann mit dem neuen Feld vergleichen
        d_sorted = np.sort(dist[mine])[::-1]
        top, second = d_sorted[0], (d_sorted[1] if len(d_sorted) > 1 else 0)
        n_top = int((dist[mine] == top).sum())
        others_max = np.where((dist[starts] == top) & (n_top == 1), second, top)
        X[:, f + 1] = np.maximum(others_max, dist[dests]) / self.max_dist
        return X


# ---------------------------------------------------------------------------
# 2. Das Netz: schätzt die Gewinnwahrscheinlichkeit
# ---------------------------------------------------------------------------

class ValueNet:
    """Kleines neuronales Netz: Eingabe -> versteckte Schicht (tanh) -> Ausgabe (sigmoid).

    Ausgabe V(x) in (0, 1) = geschätzte Wahrscheinlichkeit, dass der Spieler,
    aus dessen Sicht x kodiert ist, die Partie gewinnt.
    """

    def __init__(self, n_in, n_hidden=40, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.1, (n_hidden, n_in))
        self.b1 = np.zeros(n_hidden)
        self.w2 = rng.normal(0, 0.1, n_hidden)
        self.b2 = 0.0

    def value(self, X):
        """X: ein Vektor oder eine Matrix (eine Stellung pro Zeile)."""
        h = np.tanh(X @ self.W1.T + self.b1)
        return 1 / (1 + np.exp(-(h @ self.w2 + self.b2)))

    def update(self, x, target, lr):
        """Ein Gradientenschritt, der V(x) ein Stück in Richtung 'target' schiebt.

        Wir minimieren (target - V)^2 / 2. Die Ableitungen rechnen wir von Hand
        mit der Kettenregel aus (Backpropagation).
        """
        h = np.tanh(self.W1 @ x + self.b1)
        v = 1 / (1 + np.exp(-(h @ self.w2 + self.b2)))
        delta = target - v                   # TD-Fehler
        dv = v * (1 - v)                     # Ableitung der Sigmoid-Funktion
        dh = dv * self.w2 * (1 - h ** 2)     # Ableitung durch tanh zurück
        self.w2 += lr * delta * dv * h
        self.b2 += lr * delta * dv
        self.W1 += lr * delta * np.outer(dh, x)
        self.b1 += lr * delta * dh
        return delta

    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, w2=self.w2, b2=self.b2)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        net = cls.__new__(cls)
        net.W1, net.b1, net.w2 = data["W1"], data["b1"], data["w2"]
        net.b2 = float(data["b2"])
        return net


# ---------------------------------------------------------------------------
# 3. Züge auswählen
# ---------------------------------------------------------------------------

def afterstates(game, encoder):
    """Alle legalen Züge und die Stellungen danach, aus Sicht des Ziehenden kodiert."""
    moves = all_moves(game)
    return moves, encoder.encode_afterstates(game, moves)


def choose(game, net, encoder, epsilon=0.0, rng=random):
    """Zug mit der höchsten geschätzten Gewinnchance. Mit Wahrscheinlichkeit
    epsilon stattdessen ein zufälliger Zug (Exploration)."""
    moves, X = afterstates(game, encoder)
    if not moves:
        return None                     # kein legaler Zug: Spieler muss aussetzen
    values = net.value(X)
    if rng.random() < epsilon:
        i = rng.randrange(len(moves))
    else:
        i = int(np.argmax(values))
    return moves[i], X[i], values[i]


def adjudicate(game):
    """Partie nach dem Zuglimit beenden: Wer näher am Ziel ist, gewinnt.
    Rückgabe: Ergebnis aus Sicht von Spieler 0 (1 = Sieg, 0 = Niederlage, 0.5 = Remis)."""
    r0, r1 = remaining(game, 0), remaining(game, 1)
    return 1.0 if r0 < r1 else 0.0 if r0 > r1 else 0.5


# ---------------------------------------------------------------------------
# 4. Training durch Self-Play
# ---------------------------------------------------------------------------

def self_play_game(net, encoder, n, include_edge, lr, epsilon, max_moves, rng):
    """Spielt eine Partie gegen sich selbst und lernt dabei (TD(0)).

    Idee: Nach meinem Zug schätze ich V(meine Stellung). Nach dem Gegnerzug
    weiß ich mehr: Der Gegner hält seine Stellung für V'. Für mich heißt das
    eine Gewinnchance von 1 - V'. Also schiebe ich meine alte Schätzung
    in Richtung 1 - V'. Am Ende der Partie zählt das echte Ergebnis.
    """
    game = Game(n, include_edge)
    last = [None, None]        # letzte Stellung jedes Spielers (aus seiner Sicht)

    while True:
        player = game.current
        choice = choose(game, net, encoder, epsilon, rng)
        if choice is None:                             # eingeklemmt: aussetzen
            game.pass_turn()
            if game.move_count >= max_moves and last[0] is not None and last[1] is not None:
                result0 = adjudicate(game)
                net.update(last[0], result0, lr)
                net.update(last[1], 1.0 - result0, lr)
                return game.move_count
            continue
        (start, dest), x, v = choice
        game.make_move(start, dest)

        if game.winner is not None:                    # ich habe gewonnen
            net.update(x, 1.0, lr)
            if last[1 - player] is not None:
                net.update(last[1 - player], 0.0, lr)  # der Gegner hat verloren
            return game.move_count

        if last[1 - player] is not None:               # TD-Schritt für den Gegner
            net.update(last[1 - player], 1.0 - v, lr)
        last[player] = x

        if game.move_count >= max_moves:               # Zuglimit: Schiedsspruch
            result0 = adjudicate(game)
            net.update(last[0], result0, lr)
            net.update(last[1], 1.0 - result0, lr)
            return game.move_count


def play_vs(net, encoder, opponent, n, games, include_edge=False, max_moves=300, seed=0):
    """Testspiele: Netz (ohne Exploration) gegen eine andere KI, abwechselnd Weiß/Schwarz.
    Rückgabe: Anteil der gewonnenen Partien (Schiedssprüche zählen mit)."""
    rng = random.Random(seed)
    score = 0.0
    for i in range(games):
        game = Game(n, include_edge)
        net_player = i % 2
        while game.winner is None and game.move_count < max_moves:
            if not all_moves(game):
                game.pass_turn()                       # eingeklemmt: aussetzen
                continue
            if game.current == net_player:
                move, _, _ = choose(game, net, encoder)
            else:
                move = opponent(game, rng)
            game.make_move(*move)
        if game.winner is not None:
            score += 1.0 if game.winner == net_player else 0.0
        else:
            result0 = adjudicate(game)
            score += result0 if net_player == 0 else 1.0 - result0
    return score / games


def net_file(n, include_edge):
    """Dateiname für das Netz, z.B. value_net_n3.npz oder value_net_n4_edge.npz."""
    return f"value_net_n{n}{'_edge' if include_edge else ''}.npz"


def schedule(start, end, progress):
    """Linear von 'start' nach 'end', während 'progress' von 0 nach 1 läuft."""
    return start + (end - start) * min(progress, 1.0)


def train(n=3, include_edge=False, episodes=12000, lr=0.1, lr_end=None,
          epsilon=0.1, epsilon_end=None, max_moves=None,
          eval_every=2000, eval_games=60, seed=0, save_path=None):
    """lr und epsilon fallen im Lauf des Trainings linear auf lr_end bzw. epsilon_end.
    Ohne Angabe bleiben sie konstant."""
    if max_moves is None:
        max_moves = 200 if n == 3 else 400    # größeres Brett -> längere Partien
    if lr_end is None:
        lr_end = lr
    if epsilon_end is None:
        epsilon_end = epsilon
    rng = random.Random(seed)
    encoder = Encoder(Game(n, include_edge))
    net = ValueNet(encoder.size, seed=seed)
    greedy = lambda g, r: greedy_move(g, r)

    history = []
    best_rate = -1.0
    t0 = time.time()
    lengths = []
    for ep in range(1, episodes + 1):
        progress = ep / episodes
        lr_now = schedule(lr, lr_end, progress)
        eps_now = schedule(epsilon, epsilon_end, progress)
        lengths.append(self_play_game(net, encoder, n, include_edge, lr_now, eps_now, max_moves, rng))
        if ep % 100 == 0:
            # kurzes Lebenszeichen in derselben Zeile, damit man sieht, dass es läuft
            print(f"  Partie {ep:6d} ...  {time.time() - t0:5.0f} s", end="\r", flush=True)
        if ep % eval_every == 0:
            rate = play_vs(net, encoder, greedy, n, eval_games, include_edge,
                           max_moves=max_moves, seed=ep)
            history.append((ep, rate))
            # Nur speichern, wenn das Netz mindestens so gut ist wie das bisher beste.
            # Das Training schwankt, so geht ein guter Zwischenstand nicht verloren.
            saved = save_path is not None and rate >= best_rate
            if saved:
                best_rate = rate
                net.save(save_path)
            print(f"Partie {ep:6d} | Länge Ø {np.mean(lengths[-eval_every:]):5.1f} | "
                  f"gegen Greedy: {rate:5.1%} | lr {lr_now:.3f} | eps {eps_now:.3f} | "
                  f"{time.time() - t0:5.0f} s" + ("  (gespeichert)" if saved else ""))
    return net, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sternhalma-Agent per Self-Play trainieren")
    parser.add_argument("--n", type=int, default=3, help="Reihen pro Zacke (3 = klein, 4 = Standard)")
    parser.add_argument("--edge", action="store_true", help="5. Reihe mit Figuren (15 statt 10 bei n=4)")
    parser.add_argument("--episodes", type=int, default=12000, help="Anzahl Trainingspartien")
    parser.add_argument("--lr", type=float, default=0.1, help="Lernrate am Anfang")
    parser.add_argument("--lr-end", type=float, default=None, help="Lernrate am Ende (Standard: wie --lr)")
    parser.add_argument("--epsilon", type=float, default=0.1, help="Anteil zufälliger Züge am Anfang")
    parser.add_argument("--epsilon-end", type=float, default=None, help="Anteil am Ende (Standard: wie --epsilon)")
    args = parser.parse_args()

    path = net_file(args.n, args.edge)
    print(f"Training auf n={args.n}, {'mit' if args.edge else 'ohne'} 5. Reihe, "
          f"{args.episodes} Partien -> {path}")
    train(n=args.n, include_edge=args.edge, episodes=args.episodes,
          lr=args.lr, lr_end=args.lr_end, epsilon=args.epsilon, epsilon_end=args.epsilon_end,
          save_path=path)