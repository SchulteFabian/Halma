# Halma with Reinforcement Learning

The other day I played Halma with my mother and I lost. Hence, I thought this might be a nice little project to start learning some basics of Reinforcement Learning. For now, I managed to implement a 1v1 version of the game and to train an agent that I didn't manage to defeat. Later I might add more players or try to transition to pyTorch. 

![Screenshot](docs/screenshot.png)


## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python board.py                      # play against the computer
```


```bash
python board.py --net nets/value_net_n4_edge.npz   # choose a specific network
python board.py --n 3 --no-edge                    # small board (73 cells, 6 pieces)
```

## Training and evaluation

```bash
# train a value network by self-play (standard board, 15 pieces)
python rl.py --n 4 --edge --episodes 30000 --lr 0.05 --lr-end 0.005 --epsilon 0.2 --out nets/my_net.npz

# several runs in parallel, one per CPU core (settings in experiments.py)
python experiments.py

# evaluate: win rate with confidence interval against fixed opponents
python evaluate.py nets/my_net.npz --vs greedy stark --games 200
python evaluate.py nets/my_net.npz:d3 --vs nets/other_net.npz:d3   # with depth-3 search
```


## Project structure

| File | Contents |
|---|---|
| `game.py` | Board, rules, move generation (no graphics) |
| `board.py` | pygame window: drawing, mouse input, animations, clocks |
| `ai.py` | Greedy and Minimax opponents |
| `rl.py` | State encoding, value network, TD self-play training |
| `netsearch.py` | Alpha-Beta search using the learned network |
| `evaluate.py` | Parallel evaluation with Wilson confidence intervals |
| `experiments.py` | Several training runs in parallel (joblib) |
| `nets/` | Trained networks |



