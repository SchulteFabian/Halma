import argparse
import math
import os
import threading
import pygame

from game import Game, POINTS
from ai import all_moves, greedy_move, minimax_move

# Startoptionen, z.B.:  python board.py --net nets/lauf_30k.npz
#                       python board.py --n 3 --no-edge
parser = argparse.ArgumentParser(description="Sternhalma spielen")
parser.add_argument("--n", type=int, default=4, help="Reihen pro Zacke (3 = klein, 4 = Standard)")
parser.add_argument("--edge", action=argparse.BooleanOptionalAction, default=True,
                    help="5. Reihe mit Figuren füllen (--no-edge: ohne)")
parser.add_argument("--net", default=None, help="Netz-Datei für die Stufe RL")
args = parser.parse_args()

N = args.n
INCLUDE_EDGE = args.edge
HERE = os.path.dirname(os.path.abspath(__file__))   # Ordner, in dem board.py liegt
NET_FILE = args.net or os.path.join(HERE, "nets", f"value_net_n{N}{'_edge' if INCLUDE_EDGE else ''}.npz")
START_SIZE = 800     # Fenstergröße beim Start (quadratisch)

BACKGROUND = (235, 225, 205)
BLACK = (0, 0, 0)
POINT_COLORS = [
    (110, 150, 220),   # blau
    (120, 190, 120),   # grün
    (220, 110, 100),   # rot
    (110, 150, 220),   # blau
    (120, 190, 120),   # grün
    (220, 110, 100),   # rot
]

# Spielerfarben: (Grundfarbe, Glanzpunkt, Name)
PLAYERS = [
    ((240, 238, 230), (255, 255, 255), "Weiß"),
    ((45, 45, 50), (120, 120, 130), "Schwarz"),
]
HIGHLIGHT = (255, 200, 0)
JUMP_TIME = 0.15   # Sekunden pro Teilstück bei der Zuganimation
AI_MIN_TIME = 0.5  # Mindest-"Bedenkzeit" der KI in Sekunden, damit man ihre Züge verfolgen kann

# Stärkestufen des Computers: (Name, Funktion, die einen Zug berechnet)
AI_LEVELS = [
    ("leicht", lambda g: greedy_move(g)),
    ("stark", lambda g: minimax_move(g, depth=3, beam=20)),
]

# Falls es ein trainiertes Netz für diese Brettgröße gibt: als dritte Stufe "RL" anbieten
if os.path.exists(NET_FILE):
    from rl import ValueNet, Encoder, choose
    from netsearch import search_move
    net = ValueNet.load(NET_FILE)
    encoder = Encoder(Game(N, include_edge=INCLUDE_EDGE))
    if net.W1.shape[1] == encoder.size:
        AI_LEVELS.append(("RL", lambda g: choose(g, net, encoder)[0]))
        AI_LEVELS.append(("RL + Suche", lambda g: search_move(g, net, encoder, depth=3, beam=10)))
        print(f"Netz geladen: {NET_FILE}")
    else:
        print(f"{NET_FILE} passt nicht zur Eingabe von rl.py (altes Netz?). Bitte neu trainieren: python rl.py")
else:
    print(f"Kein Netz für dieses Brett gefunden ({NET_FILE}), Stufe RL nicht verfügbar")

# 3 der 6 Nachbarrichtungen genügen für die Linien, sonst zeichnen wir jede doppelt
LINE_DIRECTIONS = [(1, -1, 0), (1, 0, -1), (0, 1, -1)]


# --- Größen, die von der Fenstergröße abhängen -------------------------------
# Alle Maße sind für ein 800x800-Fenster gedacht und werden mit K skaliert.
# layout() setzt sie neu, sobald sich die Fenstergröße ändert.

def layout(w, h):
    global W, H, K, S, font, big_font, small_font, lines, triangles
    W, H = w, h
    K = max(min(w, h) / 800, 0.3)    # Skalierungsfaktor, nicht kleiner als 0.3
    S = 24 * K * 4 / N               # Abstandsmaß des Bretts in Pixel (kleines Brett größer zeichnen)
    font = pygame.font.SysFont(None, round(40 * K))
    big_font = pygame.font.SysFont(None, round(80 * K))
    small_font = pygame.font.SysFont(None, round(28 * K))

    # Linien und Zacken vorab berechnen, sie ändern sich nur mit der Fenstergröße
    lines = []
    for c in game.cells:
        for d in LINE_DIRECTIONS:
            nb = (c[0] + d[0], c[1] + d[1], c[2] + d[2])
            if nb in game.cell_set:
                lines.append((to_pixel(c), to_pixel(nb)))
    triangles = [[to_pixel(c) for c in triangle_corners(idx, sign, N)] for idx, sign in POINTS]


def px(value):
    """Ein Maß aus dem 800er-Fenster auf die aktuelle Größe umrechnen (mind. 1 Pixel)."""
    return max(1, round(value * K))


def to_pixel(c):
    x, y, z = c
    px_ = W / 2 + S * math.sqrt(3) / 2 * (x - y)
    py_ = H / 2 + S * 1.5 * z
    return px_, py_


def cube_round(fx, fy, fz):
    """Rundet gebrochene Würfelkoordinaten auf das nächste Feld."""
    rx, ry, rz = round(fx), round(fy), round(fz)
    dx, dy, dz = abs(rx - fx), abs(ry - fy), abs(rz - fz)
    if dx > dy and dx > dz:
        rx = -ry - rz
    elif dy > dz:
        ry = -rx - rz
    else:
        rz = -rx - ry
    return (rx, ry, rz)


def from_pixel(mx, my):
    """Umkehrung von to_pixel: Bildschirmposition -> Feld (oder None außerhalb des Bretts)."""
    z = (my - H / 2) / (1.5 * S)
    h = (mx - W / 2) / (S * math.sqrt(3) / 2)     # h = x - y
    c = cube_round((h - z) / 2, (-z - h) / 2, z)
    return c if c in game.cell_set else None


def triangle_corners(idx, sign, n):
    """Die drei Eckfelder einer Zacke (Spitze + 2 Ecken des Sechsecks)."""
    j, k = [i for i in range(3) if i != idx]
    tip = [0, 0, 0]
    tip[idx], tip[j], tip[k] = 2 * n * sign, -n * sign, -n * sign
    c1 = [0, 0, 0]
    c1[idx], c1[j], c1[k] = n * sign, -n * sign, 0
    c2 = [0, 0, 0]
    c2[idx], c2[j], c2[k] = n * sign, 0, -n * sign
    return [tuple(tip), tuple(c1), tuple(c2)]


def draw_piece(surface, pos, player):
    """Zeichnet eine Spielfigur als Murmel: Schatten, Kugel, Umriss, Glanzpunkt."""
    base, shine, _ = PLAYERS[player]
    x, y = pos
    r = 13 * K * 4 / N
    pygame.draw.circle(surface, (60, 50, 40), (x + 2 * K, y + 3 * K), r)        # Schatten
    pygame.draw.circle(surface, base, (x, y), r)                                 # Kugel
    pygame.draw.circle(surface, (20, 20, 20), (x, y), r, width=1)                # Umriss
    pygame.draw.circle(surface, shine, (x - r * 0.35, y - r * 0.35), r * 0.3)    # Glanzpunkt


def format_time(ms):
    s = int(ms // 1000)
    return f"{s // 60:02d}:{s % 60:02d}"


def animated_position(anim, now):
    """Wo die gerade ziehende Figur zum Zeitpunkt 'now' gezeichnet wird."""
    path = anim["path"]
    t = (now - anim["start"]) / 1000 / JUMP_TIME   # wie viele Teilstücke schon geschafft sind
    i = min(int(t), len(path) - 2)
    frac = min(t - i, 1.0)
    (x0, y0), (x1, y1) = to_pixel(path[i]), to_pixel(path[i + 1])
    return x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac


def start_ai(game, level):
    """Startet die KI in einem eigenen Thread, damit das Fenster nicht einfriert.
    Gibt ein Dictionary zurück, in das der Thread sein Ergebnis schreibt."""
    job = {"move": None, "started": pygame.time.get_ticks()}

    def work():
        _, choose_move = AI_LEVELS[level]
        job["move"] = choose_move(game.copy())   # auf einer Kopie rechnen

    threading.Thread(target=work, daemon=True).start()
    return job


game = Game(N, include_edge=INCLUDE_EDGE)

pygame.init()
# RESIZABLE: Das Fenster lässt sich mit der Maus am Rand größer und kleiner ziehen
screen = pygame.display.set_mode((START_SIZE, START_SIZE), pygame.RESIZABLE)
pygame.display.set_caption("Sternhalma")
clock = pygame.time.Clock()
layout(START_SIZE, START_SIZE)

selected = None    # ausgewählte Figur
targets = {}       # mögliche Zielfelder der ausgewählten Figur: Zielfeld -> Pfad
anim = None        # laufende Zuganimation: {"path", "start", "dest"}
clocks = [0, 0]    # verbrauchte Bedenkzeit pro Spieler in Millisekunden
computer = [False, True]   # welche Spieler vom Computer gespielt werden (Weiß, Schwarz)
ai_job = None      # laufende KI-Berechnung
ai_level = len(AI_LEVELS) - 1   # Start mit der letzten (stärksten bzw. RL-)Stufe
running = True
while running:
    dt = clock.tick(60)                     # Millisekunden seit dem letzten Frame
    now = pygame.time.get_ticks()
    if game.winner is None:
        clocks[game.current] += dt          # Schachuhr: nur die Zeit des Spielers am Zug läuft

    if anim is not None and now - anim["start"] >= JUMP_TIME * 1000 * (len(anim["path"]) - 1):
        anim = None                         # Animation fertig

    # Hat der Spieler am Zug keinen legalen Zug (alle Figuren eingeklemmt), setzt er aus
    if anim is None and game.winner is None and ai_job is None and not all_moves(game):
        game.pass_turn()
        selected, targets = None, {}

    # KI: Rechnung starten, wenn sie am Zug ist; Zug ausführen, sobald er fertig ist
    if anim is None and game.winner is None and computer[game.current]:
        if ai_job is None:
            ai_job = start_ai(game, ai_level)
        elif ai_job["move"] is not None and now - ai_job["started"] >= AI_MIN_TIME * 1000:
            start, dest = ai_job["move"]
            anim = {"path": game.moves_from(start)[dest], "start": now, "dest": dest}
            game.play(start, dest)
            ai_job = None

    hovered = from_pixel(*pygame.mouse.get_pos())   # Feld unter dem Mauszeiger
    can_click = anim is None and game.winner is None and not computer[game.current]
    # Nur eigene Figuren des Spielers am Zug lassen sich auswählen
    hover_ok = can_click and hovered is not None and game.occ.get(hovered) == game.current

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.VIDEORESIZE:
            # Fenster wurde mit der Maus vergrößert oder verkleinert: alles neu ausrichten
            layout(event.w, event.h)

        elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
            # R = neues Spiel
            game = Game(N, include_edge=INCLUDE_EDGE)
            selected, targets, anim, clocks, ai_job = None, {}, None, [0, 0], None

        elif event.type == pygame.KEYDOWN and event.key in (pygame.K_w, pygame.K_c):
            # W = Weiß, C = Schwarz zwischen Mensch und Computer umschalten
            player = 0 if event.key == pygame.K_w else 1
            computer[player] = not computer[player]
            ai_job = None
            selected, targets = None, {}

        elif event.type == pygame.KEYDOWN and event.key == pygame.K_s:
            # S = Stärke des Computers wechseln
            ai_level = (ai_level + 1) % len(AI_LEVELS)
            ai_job = None

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and can_click:
            clicked = from_pixel(*event.pos)
            if clicked in targets:
                # Zug ausführen: Spielstand sofort ändern, Bewegung nur grafisch nachspielen
                anim = {"path": targets[clicked], "start": now, "dest": clicked}
                game.play(selected, clicked)
                selected, targets = None, {}
            elif clicked is not None and game.occ.get(clicked) == game.current and clicked != selected:
                selected = clicked
                targets = game.moves_from(selected)
            else:
                selected, targets = None, {}

    # 1. Hintergrund
    screen.fill(BACKGROUND)

    # 2. Farbige Zacken
    for poly, color in zip(triangles, POINT_COLORS):
        pygame.draw.polygon(screen, color, poly)

    # 3. Linien zwischen benachbarten Feldern
    for a, b in lines:
        pygame.draw.aaline(screen, BLACK, a, b)

    # 4. Punkte
    for c in game.cells:
        pygame.draw.circle(screen, BLACK, to_pixel(c), 6 * K * 4 / N)

    # 5. Figuren (die gerade ziehende Figur kommt erst in Schritt 8, damit sie oben liegt)
    for c, player in game.occ.items():
        if anim is None or c != anim["dest"]:
            draw_piece(screen, to_pixel(c), player)

    # 6. Markierungen: Hover als grauer Ring, Auswahl als gelber Ring
    ring = 17 * K * 4 / N
    if hover_ok and hovered != selected:
        pygame.draw.circle(screen, (90, 90, 90), to_pixel(hovered), ring, width=px(2))
    if selected is not None:
        pygame.draw.circle(screen, HIGHLIGHT, to_pixel(selected), ring, width=px(4))

    # 7. Mögliche Zielfelder als gelbe Punkte, Pfad zum Ziel unter der Maus als Linie
    for t in targets:
        pygame.draw.circle(screen, HIGHLIGHT, to_pixel(t), 8 * K * 4 / N)
        pygame.draw.circle(screen, BLACK, to_pixel(t), 8 * K * 4 / N, width=1)
    if hovered in targets:
        path = [to_pixel(c) for c in targets[hovered]]
        pygame.draw.lines(screen, HIGHLIGHT, False, path, width=px(4))
        pygame.draw.circle(screen, HIGHLIGHT, to_pixel(hovered), ring, width=px(4))

    # 8. Ziehende Figur
    if anim is not None:
        draw_piece(screen, animated_position(anim, now), game.occ[anim["dest"]])

    # 9. Schachuhren: Weiß links, Schwarz rechts, Spieler am Zug gelb unterstrichen
    margin = px(20)
    for player in (0, 1):
        text = font.render(f"{PLAYERS[player][2]}  {format_time(clocks[player])}", True, BLACK)
        x = margin if player == 0 else W - text.get_width() - margin
        screen.blit(text, (x, margin))
        if player == game.current and game.winner is None:
            y = margin + text.get_height() + px(3)
            pygame.draw.line(screen, HIGHLIGHT, (x, y), (x + text.get_width(), y), px(4))

    # 10. Unten: aktuelle Einstellung und Tastenbelegung
    def who(player):
        return f"Computer: {AI_LEVELS[ai_level][0]}" if computer[player] else "Mensch"
    status = f"Weiß: {who(0)}   |   Schwarz: {who(1)}"
    info = font.render(status, True, BLACK)
    if info.get_width() > W - 2 * margin:            # zu breit: kleinere Schrift
        info = small_font.render(status, True, BLACK)
    screen.blit(info, info.get_rect(center=(W / 2, H - 55 * K)))
    keys = small_font.render("W / C: Weiß / Schwarz Mensch oder Computer     S: Stärke     R: Neues Spiel", True, (90, 80, 70))
    screen.blit(keys, keys.get_rect(center=(W / 2, H - 22 * K)))

    # 11. Siegmeldung
    if game.winner is not None and anim is None:
        msg = big_font.render(f"{PLAYERS[game.winner][2]} gewinnt!", True, BLACK)
        hint = font.render(f"in {game.move_count} Zügen  -  R für neues Spiel", True, BLACK)
        msg_rect = msg.get_rect(center=(W / 2, H / 2 - 15 * K))
        hint_rect = hint.get_rect(center=(W / 2, H / 2 + 40 * K))
        box = msg_rect.union(hint_rect).inflate(px(40), px(30))
        pygame.draw.rect(screen, BACKGROUND, box, border_radius=px(12))
        pygame.draw.rect(screen, BLACK, box, width=px(2), border_radius=px(12))
        screen.blit(msg, msg_rect)
        screen.blit(hint, hint_rect)

    pygame.display.flip()

pygame.quit()