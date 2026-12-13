"""Computergegner für Sternhalma."""

import random

from game import POINTS

WIN_SCORE = 10_000


def distance(a, b):
    """Abstand zweier Felder = Anzahl Schritte auf dem Hexagonalgitter."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2]))


def target_tip(game, player):
    """Die Spitze der Zielzacke, also das Feld, das am weitesten weg vom Start liegt."""
    idx, sign = POINTS[game.target_points[player]]
    tip = [-game.n * sign] * 3
    tip[idx] = 2 * game.n * sign
    return tuple(tip)


def remaining(game, player):
    """Wie weit 'player' noch vom Ziel weg ist (kleiner = besser).

    Summe der Abstände aller Figuren zur Zielspitze, plus der Abstand der
    hintersten Figur als Extra-Strafe, damit keine Nachzügler zurückbleiben.
    """
    tip = target_tip(game, player)
    dists = [distance(c, tip) for c in game.pieces(player)]
    return sum(dists) + max(dists)


def evaluate(game, player):
    """Bewertung der Stellung aus Sicht von 'player' (größer = besser)."""
    if game.winner is not None:
        return WIN_SCORE if game.winner == player else -WIN_SCORE
    return remaining(game, 1 - player) - remaining(game, player)


def all_moves(game):
    """Alle legalen Züge des Spielers am Zug als Liste von (start, ziel)."""
    return [(start, dest)
            for start in game.pieces(game.current)
            for dest in game.moves_from(start)]


def greedy_move(game, rng=random):
    """Probiert jeden Zug aus und nimmt den mit der besten Bewertung danach.
    Bei Gleichstand entscheidet der Zufall."""
    player = game.current
    best_move, best_score = None, None
    for start, dest in all_moves(game):
        after = game.copy()
        after.play(start, dest)
        score = (evaluate(after, player), rng.random())
        if best_score is None or score > best_score:
            best_move, best_score = (start, dest), score
    return best_move


def ordered_moves(game, limit=None):
    """Alle Züge, sortiert nach Fortschritt Richtung Ziel (beste zuerst).
    Mit 'limit' werden nur die besten 'limit' Züge zurückgegeben."""
    tip = target_tip(game, game.current)
    moves = all_moves(game)
    moves.sort(key=lambda m: distance(m[1], tip) - distance(m[0], tip))
    return moves[:limit] if limit else moves


def negamax(game, depth, alpha, beta, player, beam):
    """Wert der Stellung aus Sicht von 'player' (der hier am Zug ist), 'depth' Züge tief gesucht.

    Negamax ist Minimax mit einem Trick: Der Wert für mich ist minus der Wert für den
    Gegner. Dadurch braucht man nur eine Funktion statt getrennter Max- und Min-Teile.
    alpha = was ich sicher schon erreichen kann, beta = was der Gegner mir höchstens zugesteht.
    """
    if game.winner is not None:
        # Schnelle Siege sind besser als langsame, deshalb + depth
        return (WIN_SCORE + depth) * (1 if game.winner == player else -1)
    if depth == 0:
        return evaluate(game, player)

    best = -float("inf")
    for start, dest in ordered_moves(game, beam):
        previous = game.make_move(start, dest)
        value = -negamax(game, depth - 1, -beta, -alpha, 1 - player, beam)
        game.undo_move(start, dest, previous)

        best = max(best, value)
        alpha = max(alpha, value)
        if alpha >= beta:
            break   # Beta-Schnitt: der Gegner würde diese Stellung nie zulassen
    return best


def minimax_move(game, depth=2, beam=None, rng=random):
    """Bester Zug laut Alpha-Beta-Suche der Tiefe 'depth'.

    beam: In tieferen Ebenen nur die 'beam' vielversprechendsten Züge ansehen.
    Das ist eine Abkürzung (man kann gute Züge übersehen), macht Tiefe 3 aber erst bezahlbar.
    """
    player = game.current
    alpha, beta = -float("inf"), float("inf")
    best_move, best_score = None, None
    moves = ordered_moves(game)          # an der Wurzel alle Züge ansehen
    for start, dest in moves:
        previous = game.make_move(start, dest)
        value = -negamax(game, depth - 1, -beta, -alpha, 1 - player, beam)
        game.undo_move(start, dest, previous)

        score = (value, rng.random())    # Zufall entscheidet bei Gleichstand
        if best_score is None or score > best_score:
            best_move, best_score = (start, dest), score
        alpha = max(alpha, value)
        return best_move