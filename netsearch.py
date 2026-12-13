"""7d: Alpha-Beta-Suche mit dem gelernten Netz als Bewertung.

Die Suche schaut 'depth' Züge voraus. An den Blättern bewertet das Netz die
Stellung, statt unserer handgeschriebenen Formel aus ai.py. In den inneren
Knoten sortiert das Netz die Züge und nur die 'beam' besten werden untersucht.
"""

import random

import numpy as np

from ai import all_moves

WIN = 1000.0   # Wert eines Gewinns; Netzwerte liegen zwischen -1 und 1


def child_scores(game, net, encoder, moves):
    """Bewertung aller Züge aus Sicht des Spielers am Zug, als Score in [-1, 1].

    Das Netz liefert die Gewinnwahrscheinlichkeit V nach dem Zug; 2V - 1 macht daraus
    einen Score, bei dem 'gut für mich = schlecht für den Gegner' einfach -Score ist.
    Gewinnzüge bekommen den Wert WIN.
    """
    scores = 2 * net.value(encoder.encode_afterstates(game, moves)) - 1

    # Gewinnzüge erkennen: Ist im Ziel nur noch ein Feld frei, gewinnt jeder Zug,
    # der eine Figur von außen genau dorthin bringt.
    target = game.targets[game.current]
    empty = [c for c in target if c not in game.occ]
    if len(empty) == 1:
        for i, (start, dest) in enumerate(moves):
            if dest == empty[0] and start not in target:
                scores[i] = WIN
    return scores


def negamax(game, net, encoder, depth, alpha, beta, beam):
    """Wert der Stellung für den Spieler am Zug, 'depth' Züge tief gesucht."""
    moves = all_moves(game)
    if not moves:
        return 0.0
    scores = child_scores(game, net, encoder, moves)
    if depth == 1:
        return float(scores.max())                # letzte Ebene: alle Züge im Block bewertet

    best = -np.inf
    for i in np.argsort(-scores)[:beam]:          # beste Züge laut Netz zuerst
        if scores[i] >= WIN:
            return WIN + depth                    # sofortiger Gewinn, früher ist besser
        start, dest = moves[i]
        previous = game.make_move(start, dest)
        value = -negamax(game, net, encoder, depth - 1, -beta, -alpha, beam)
        game.undo_move(start, dest, previous)
        best = max(best, value)
        alpha = max(alpha, value)
        if alpha >= beta:
            break                                 # Beta-Schnitt
    return best


def search_move(game, net, encoder, depth=2, beam=10, rng=random):
    """Bester Zug laut Suche. depth=1 entspricht genau dem reinen Netz.
    Gibt None zurück, wenn es keinen legalen Zug gibt."""
    moves = all_moves(game)
    if not moves:
        return None
    scores = child_scores(game, net, encoder, moves)
    if depth == 1:
        return moves[int(np.argmax(scores))]

    alpha, beta = -np.inf, np.inf
    best_move, best_value = None, -np.inf
    for i in np.argsort(-scores):                 # an der Wurzel alle Züge, gut sortiert
        if scores[i] >= WIN:
            return moves[i]
        start, dest = moves[i]
        previous = game.make_move(start, dest)
        value = -negamax(game, net, encoder, depth - 1, -beta, -alpha, beam)
        game.undo_move(start, dest, previous)
        if value > best_value:
            best_move, best_value = moves[i], value
        alpha = max(alpha, value)
    return best_move