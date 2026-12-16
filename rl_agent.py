"""Reinforcement learning: an epsilon-greedy multi-armed bandit.

Action  : which view of the photo is given to the disease model
State   : the crop selected by the user (auto, cotton or wheat)
Reward  : 1 if the user marks the result correct, 0 if wrong
The neural network is not retrained; only the agent's choice changes.
"""
import random
from PIL import ImageOps

EPSILON = 0.1          # share of scans used to explore
PRIOR_WEIGHT = 2       # imaginary scans behind each starting value
ACTIONS = {"full": "Full photo", "center": "Centre 80%", "zoom": "Zoom 60%", "contrast": "Contrast boost"}
START = {"full": 0.8, "center": 0.5, "zoom": 0.5, "contrast": 0.5}


def apply(action, img):
    if action == "contrast":
        return ImageOps.autocontrast(img, cutoff=1)
    keep = {"center": 0.8, "zoom": 0.6}.get(action, 1.0)
    w, h = img.size
    dx, dy = int(w * (1 - keep) / 2), int(h * (1 - keep) / 2)
    return img.crop((dx, dy, w - dx, h - dy))


def table(db, state):
    """Scans with feedback, reward total and estimated value of every action."""
    rows = db.execute("SELECT arm, COUNT(*) n, SUM(feedback) r FROM scans "
                      "WHERE state=? AND feedback IS NOT NULL GROUP BY arm", (state,)).fetchall()
    seen = {row["arm"]: (row["n"], row["r"]) for row in rows}
    out = []
    for a, name in ACTIONS.items():
        n, r = seen.get(a, (0, 0))
        value = (r + START[a] * PRIOR_WEIGHT) / (n + PRIOR_WEIGHT)
        out.append(dict(action=a, name=name, n=n, reward=r, value=value))
    return out


def choose(db, state):
    if random.random() < EPSILON:
        return random.choice(list(ACTIONS))
    return max(table(db, state), key=lambda row: row["value"])["action"]
