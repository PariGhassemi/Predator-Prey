# AI.py (FEATURE-BASED ONLY — no absolute-position Q tables)
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
import random

Pos = Tuple[int, int]

# Actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT, 4=STAY
A_UP, A_RIGHT, A_DOWN, A_LEFT, A_STAY = 0, 1, 2, 3, 4
ALL_ACTIONS = [A_UP, A_RIGHT, A_DOWN, A_LEFT, A_STAY]


# ---------- Baselines ----------
def greedy_to_prey(pred: Pos, prey: Pos, rng: random.Random) -> int:
    """Greedy chase using Manhattan-like direction (baseline)."""
    r, c = pred
    pr, pc = prey
    opts = []
    if pr < r: opts.append(A_UP)
    if pr > r: opts.append(A_DOWN)
    if pc < c: opts.append(A_LEFT)
    if pc > c: opts.append(A_RIGHT)
    if not opts:
        opts = [A_STAY]
    return rng.choice(opts)

def random_valid_action(env, pos: Pos, rng: random.Random) -> int:
    """Uniform over valid actions (uses env.valid_actions_from)."""
    acts = env.valid_actions_from(pos)
    return rng.choice(acts)


# ---------- Feature encoding helpers ----------
def _shortest_delta(a: int, b: int, size: int, torus: bool) -> int:
    """Signed delta from a->b; torus uses shortest wraparound."""
    d = b - a
    if torus:
        half = size // 2
        if d > half:
            d -= size
        elif d < -half:
            d += size
    return d

def _sign_bin(d: int) -> int:
    """0: negative, 1: zero, 2: positive"""
    return 0 if d < 0 else (1 if d == 0 else 2)

def _dir9(dr: int, dc: int) -> int:
    """9-way direction index from (dr,dc) sign bins: 0..8"""
    return _sign_bin(dr) * 3 + _sign_bin(dc)

def _manhattan_wall(a: Pos, b: Pos) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def _manhattan_torus(a: Pos, b: Pos, H: int, W: int) -> int:
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    dr = min(dr, H - dr)
    dc = min(dc, W - dc)
    return dr + dc

def _dist(env, a: Pos, b: Pos) -> int:
    if env.border == "torus":
        return _manhattan_torus(a, b, env.H, env.W)
    return _manhattan_wall(a, b)

def _dist_zone(d: int) -> int:
    """
    4 zones (compact, works across 6/8/10):
      0: d==0
      1: 1..2
      2: 3..5
      3: 6+
    """
    if d == 0: return 0
    if d <= 2: return 1
    if d <= 5: return 2
    return 3

# Feature state size:
# prey_dir(9) * dist_zone(4) * same_row(2) * same_col(2) * centroid_dir(9) = 1296
FEATURE_NUM_STATES = 9 * 4 * 2 * 2 * 9

def encode_feature_state(env, predator_index: int) -> int:
    """
    Tiny feature state for predator i:
      - direction to nearest prey (9)
      - distance zone to nearest prey (4) -> near/medium/far-ish with 4 bins
      - same row with any teammate (2)
      - same col with any teammate (2)
      - direction to teammates centroid (9)
    Returns: 0..1295
    """
    pr, pc = env.preds[predator_index]
    torus = (env.border == "torus")
    mypos = (pr, pc)

    # choose nearest prey (supports 1 or 2 preys in the env)
    prey = min(env.preys, key=lambda q: _dist(env, mypos, q))
    qr, qc = prey

    dr = _shortest_delta(pr, qr, env.H, torus)
    dc = _shortest_delta(pc, qc, env.W, torus)
    prey_dir = _dir9(dr, dc)

    d = _dist(env, mypos, prey)
    z = _dist_zone(d)

    same_row = any(env.preds[j][0] == pr for j in range(env.n_pred) if j != predator_index)
    same_col = any(env.preds[j][1] == pc for j in range(env.n_pred) if j != predator_index)

    # centroid direction of teammates (rounded), fallback neutral if alone
    if env.n_pred <= 1:
        cent_dir = _dir9(0, 0)
    else:
        teammates = [env.preds[j] for j in range(env.n_pred) if j != predator_index]
        mean_r = sum(r for r, _ in teammates) / len(teammates)
        mean_c = sum(c for _, c in teammates) / len(teammates)
        cr = int(round(mean_r))
        cc = int(round(mean_c))
        cdr = _shortest_delta(pr, cr, env.H, torus)
        cdc = _shortest_delta(pc, cc, env.W, torus)
        cent_dir = _dir9(cdr, cdc)

    # pack into single integer (mixed radix)
    s = prey_dir
    s = s * 4 + z
    s = s * 2 + int(same_row)
    s = s * 2 + int(same_col)
    s = s * 9 + cent_dir
    return int(s)


# ---------- Q-learning ----------
@dataclass
class QConfig:
    alpha: float = 0.2
    alpha_min: float = 0.05
    alpha_decay: float = 0.9998
    gamma: float = 0.98
    eps: float = 1.0
    eps_min: float = 0.05
    eps_decay: float = 0.9995

class QLearningPredator:
    def __init__(self, num_states: int, num_actions: int = 5, cfg: Optional[QConfig] = None, seed: int = 0):
        self.cfg = cfg or QConfig()
        self.Q = np.zeros((num_states, num_actions), dtype=np.float32)
        self.rng = random.Random(seed)

    def act(self, state: int, valid_actions: List[int]) -> int:
        if self.rng.random() < self.cfg.eps:
            return self.rng.choice(valid_actions)
        q = self.Q[state]
        return int(max(valid_actions, key=lambda a: float(q[a])))

    def update(self, s: int, a: int, r: float, s2: int, done: bool):
        qsa = self.Q[s, a]
        target = r if done else (r + self.cfg.gamma * float(np.max(self.Q[s2])))
        self.Q[s, a] = qsa + self.cfg.alpha * (target - qsa)

    def decay(self):
        self.cfg.eps = max(self.cfg.eps_min, self.cfg.eps * self.cfg.eps_decay)
        self.cfg.alpha = max(self.cfg.alpha_min, self.cfg.alpha * self.cfg.alpha_decay)


def train_independent_q(
    env,
    episodes: int = 50_000,
    max_steps: int = 300,
    step_penalty: float = -0.01,
    seed: int = 0,
    prey_policy_fn=None,
):
    """
    Independent Q-learning with FEATURE states (tiny Q-table).
    Returns: (agents, history)

    history is a list of dicts with:
      episode, captured, steps, ep_return, done_reason, eps, alpha
    """

    if env.n_pred < 1:
        raise ValueError("Need at least 1 predator.")
    if env.n_preys < 1:
        raise ValueError("Need at least 1 prey.")

    ns = FEATURE_NUM_STATES
    agents = [QLearningPredator(ns, seed=seed + i) for i in range(env.n_pred)]
    rng = random.Random(seed)

    # default prey policy: random valid moves for each prey
    if prey_policy_fn is None:
        def prey_policy_fn(env, rng):
            return [rng.choice(env.valid_actions_from(p)) for p in env.preys]

    history = []

    for ep in range(episodes):
        env.reset()
        done = False
        ep_return = 0.0
        done_reason = "timeout"

        for t in range(max_steps):
            pred_actions = []
            states = []

            for i, ag in enumerate(agents):
                s_i = encode_feature_state(env, i)
                states.append(s_i)
                valid = env.valid_actions_from(env.preds[i]) if env.border == "wall" else ALL_ACTIONS
                pred_actions.append(ag.act(s_i, valid))

            prey_actions = prey_policy_fn(env, rng)
            res = env.step(pred_actions, prey_actions)

            done = res.done

            # step penalty is applied only when not done
            r = float(res.rewards["pred"])
            if not done:
                r += step_penalty

            ep_return += r

            for i, ag in enumerate(agents):
                s2_i = encode_feature_state(env, i)
                ag.update(states[i], pred_actions[i], r, s2_i, done)

            if done:
                done_reason = res.info.get("done_reason", "captured_unknown")
                break

        # decay once per episode
        for ag in agents:
            ag.decay()

        # record episode log
        history.append({
            "episode": ep,
            "captured": int(done),
            "steps": (t + 1),
            "ep_return": float(ep_return),
            "done_reason": done_reason,
            "eps": float(agents[0].cfg.eps),
            "alpha": float(agents[0].cfg.alpha),
        })

    return agents, history


# ---------- Save / Load (flexible number of predators) ----------
def save_qtables(agents: List[QLearningPredator], path: str = "qtables.npz") -> None:
    payload = {f"q{i}": ag.Q for i, ag in enumerate(agents)}
    payload["n_pred"] = np.array([len(agents)], dtype=np.int32)
    payload["num_states"] = np.array([agents[0].Q.shape[0]], dtype=np.int32)
    np.savez(path, **payload)

def load_qtables(path: str = "qtables.npz") -> List[np.ndarray]:
    data = np.load(path)
    keys = sorted([k for k in data.files if k.startswith("q")], key=lambda x: int(x[1:]))
    return [data[k] for k in keys]


# ---------- Runtime predator controllers (policies) ----------
class PredatorMode:
    RANDOM = "random"
    GREEDY = "greedy"
    QLEARNED = "qlearned"  # NOTE: now means FEATURE-Q learned (tiny table)

class PredatorController:
    """
    Wraps predator policy selection so main.py can call act_all(env).
    """
    def __init__(self, mode: str, seed: int = 0, qtables_path: str = "qtables.npz"):
        self.mode = mode
        self.rng = random.Random(seed)
        self.qs: Optional[List[np.ndarray]] = None
        self.qtables_path = qtables_path
        if mode == PredatorMode.QLEARNED:
            self.qs = load_qtables(qtables_path)

    def set_mode(self, mode: str):
        self.mode = mode
        if mode == PredatorMode.QLEARNED and self.qs is None:
            self.qs = load_qtables(self.qtables_path)

    def act_all(self, env) -> List[int]:
        if self.mode == PredatorMode.RANDOM:
            return [random_valid_action(env, env.preds[i], self.rng) for i in range(env.n_pred)]

        if self.mode == PredatorMode.GREEDY:
            # chase nearest prey (supports 1 or 2 preys)
            acts = []
            for i in range(env.n_pred):
                mypos = env.preds[i]
                target = min(env.preys, key=lambda q: _dist(env, mypos, q))
                acts.append(greedy_to_prey(mypos, target, self.rng))
            return acts

        if self.mode == PredatorMode.QLEARNED:
            if self.qs is None:
                self.qs = load_qtables(self.qtables_path)

            # safety: if saved tables mismatch predator count, fallback
            if len(self.qs) != env.n_pred:
                # fallback greedy if mismatch
                acts = []
                for i in range(env.n_pred):
                    mypos = env.preds[i]
                    target = min(env.preys, key=lambda q: _dist(env, mypos, q))
                    acts.append(greedy_to_prey(mypos, target, self.rng))
                return acts

            acts = []
            for i in range(env.n_pred):
                s = encode_feature_state(env, i)
                q = self.qs[i][s]
                valid = env.valid_actions_from(env.preds[i]) if env.border == "wall" else ALL_ACTIONS
                a = int(max(valid, key=lambda aa: float(q[aa])))
                acts.append(a)
            return acts

        raise ValueError(f"Unknown predator mode: {self.mode}")
