"""Spiellogik für Sternhalma, ganz ohne Grafik.

Getrennt von board.py, damit wir die Logik später auch ohne Fenster
benutzen können, z.B. für den Computergegner und fürs RL-Training.
"""

# Die 6 Nachbarrichtungen in Würfelkoordinaten
DIRECTIONS = [(1, -1, 0), (1, 0, -1), (0, 1, -1), (-1, 1, 0), (-1, 0, 1), (0, -1, 1)]

# Die 6 Zacken im Uhrzeigersinn, beginnend unten.
# (Koordinatenindex, Vorzeichen): Ein Feld c liegt in der Zacke, wenn sign * c[idx] > n.
# Zacke p liegt gegenüber von Zacke (p + 3) % 6.
POINTS = [(2, +1), (0, -1), (1, +1), (2, -1), (0, +1), (1, -1)]


def star_cells(n):
    cells = []
    for x in range(-2 * n, 2 * n + 1):
        for y in range(-2 * n, 2 * n + 1):
            c = (x, y, -x - y)
            if max(c) <= n or min(c) >= -n:
                cells.append(c)
    return cells


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


class Game:
    def __init__(self, n=4, include_edge=False):
        self.n = n
        self.include_edge = include_edge   # True: 5. Reihe gehört dazu -> 15 Figuren
        self.cells = star_cells(n)
        self.cell_set = set(self.cells)

        # Zwei Spieler: Spieler 0 startet unten (Zacke 0), Spieler 1 oben (Zacke 3).
        # Jeder muss in die gegenüberliegende Zacke.
        self.start_points = [0, 3]
        self.target_points = [(p + 3) % 6 for p in self.start_points]
        # Zielzacken einmal vorab berechnen, sie werden ständig gebraucht
        self.targets = [set(self.point_cells(p)) for p in self.target_points]

        # Spielstand: Feld -> Spielernummer. Leere Felder kommen nicht vor.
        self.occ = {}
        for player, p in enumerate(self.start_points):
            for c in self.point_cells(p):
                self.occ[c] = player

        self.current = 0      # wer ist am Zug
        self.winner = None    # Spielernummer, sobald jemand gewonnen hat
        self.move_count = 0

    def point_cells(self, p):
        """Die Felder der Zacke p: 10 Felder, oder 15 mit include_edge (bei n = 4)."""
        idx, sign = POINTS[p]
        j, k = [i for i in range(3) if i != idx]
        if self.include_edge:
            # 5. Reihe dazu, aber nur das Stück an der Sechseckkante:
            # die anderen beiden Koordinaten dürfen nicht "in Richtung der Zacke" zeigen
            return [c for c in self.cells
                    if sign * c[idx] >= self.n and sign * c[j] <= 0 and sign * c[k] <= 0]
        return [c for c in self.cells if sign * c[idx] > self.n]

    def pieces(self, player):
        return [c for c, owner in self.occ.items() if owner == player]

    def moves_from(self, start):
        """Alle Zielfelder der Figur auf 'start'.

        Rückgabe: Dictionary Zielfeld -> Pfad (Liste der Felder von start bis Ziel).
        Ein Zug ist entweder ein Schritt auf ein freies Nachbarfeld oder
        eine Kette von Sprüngen über jeweils eine Figur auf ein freies Feld.
        """
        moves = {}

        # 1. Einfache Schritte
        for d in DIRECTIONS:
            nb = add(start, d)
            if nb in self.cell_set and nb not in self.occ:
                moves[nb] = [start, nb]

        # 2. Sprungketten per Breitensuche.
        # came_from merkt sich für jedes erreichte Feld, von wo wir hingesprungen sind.
        came_from = {start: None}
        queue = [start]
        while queue:
            cur = queue.pop(0)
            for d in DIRECTIONS:
                over = add(cur, d)        # Feld, über das gesprungen wird
                land = add(over, d)       # Landefeld
                if (over in self.occ and over != start      # dort muss eine Figur stehen
                        and land in self.cell_set           # Landefeld auf dem Brett
                        and land not in self.occ            # und frei
                        and land not in came_from):         # und noch nicht besucht
                    came_from[land] = cur
                    queue.append(land)

        # Pfade rückwärts über came_from rekonstruieren
        for land in came_from:
            if land == start or land in moves:
                continue
            path = [land]
            while came_from[path[-1]] is not None:
                path.append(came_from[path[-1]])
            moves[land] = path[::-1]

        # Regel: Eine Figur, die schon in ihrer Zielzacke steht, darf sie nicht mehr verlassen
        owner = self.occ[start]
        target = self.target_cells(owner)
        if start in target:
            moves = {dest: path for dest, path in moves.items() if dest in target}

        return moves

    def target_cells(self, player):
        return self.targets[player]

    def copy(self):
        """Unabhängige Kopie des Spiels, z.B. um Züge auszuprobieren."""
        g = Game.__new__(Game)            # neues Objekt ohne __init__
        g.__dict__ = self.__dict__.copy()  # alle Attribute übernehmen
        g.occ = dict(self.occ)             # Spielstand wirklich kopieren, nicht teilen
        return g

    def has_won(self, player):
        """Gewonnen, wenn die Zielzacke voll ist und mindestens eine eigene Figur darin steht.
        Die zweite Bedingung ist die Anti-Blockade-Regel: Wer Figuren absichtlich zu Hause
        stehen lässt, kann den Gegner so nicht am Gewinnen hindern."""
        target = self.target_cells(player)
        full = all(c in self.occ for c in target)
        return full and any(self.occ[c] == player for c in target)

    def play(self, start, dest):
        """Führt einen Zug aus. Wirft einen Fehler, wenn der Zug nicht erlaubt ist."""
        if self.winner is not None:
            raise ValueError("Das Spiel ist schon vorbei")
        if self.occ.get(start) != self.current:
            raise ValueError(f"Auf {start} steht keine Figur des Spielers am Zug")
        if dest not in self.moves_from(start):
            raise ValueError(f"Zug {start} -> {dest} ist nicht erlaubt")
        self.make_move(start, dest)

    def make_move(self, start, dest):
        """Führt einen Zug OHNE Prüfung aus (schnell, für die KI).
        Gibt zurück, was undo_move braucht, um den Zug zurückzunehmen."""
        previous = (self.current, self.winner)
        player = self.occ.pop(start)
        self.occ[dest] = player
        self.move_count += 1
        if self.has_won(player):
            self.winner = player
        else:
            self.current = 1 - self.current   # bei 2 Spielern: 0 <-> 1
        return previous

    def pass_turn(self):
        """Der Spieler am Zug hat keinen legalen Zug (alle Figuren eingeklemmt) und setzt aus."""
        self.current = 1 - self.current
        self.move_count += 1

    def undo_move(self, start, dest, previous):
        """Nimmt einen mit make_move ausgeführten Zug zurück."""
        self.occ[start] = self.occ.pop(dest)
        self.move_count -= 1
        self.current, self.winner = previous