from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import random
import pygame
from AI import PredatorController, PredatorMode


Pos = Tuple[int, int]

# Actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT, 4=STAY
A_UP, A_RIGHT, A_DOWN, A_LEFT, A_STAY = 0, 1, 2, 3, 4
ACTION_NAMES = {0: "UP", 1: "RIGHT", 2: "DOWN", 3: "LEFT", 4: "STAY"}
ACTION_DELTAS = {
    A_UP: (-1, 0),
    A_RIGHT: (0, 1),
    A_DOWN: (1, 0),
    A_LEFT: (0, -1),
    A_STAY: (0, 0),
}

def clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))

@dataclass
class StepResult:
    preds: Tuple[Pos, ...]
    preys: Tuple[Pos, ...]
    rewards: Dict[str, float]
    done: bool
    info: Dict[str, object]

class PredatorPreyEnv:
    """
    Gridworld predator-prey environment.
    - Simultaneous actions -> propose targets -> resolve predator collisions -> apply prey move.
    - border="wall" or "torus"
    - capture rule: prey captured if any predator occupies prey cell AFTER move
    """
    def __init__(
        self,
        height: int = 8,
        width: int = 8,
        n_predators: int = 3,
        border: str = "wall",  # "wall" or "torus"
        seed: Optional[int] = 1,
    ):
        if border not in ("wall", "torus"):
            raise ValueError("border must be 'wall' or 'torus'")
        self.H = height
        self.W = width
        self.n_pred = n_predators
        self.border = border
        self.rng = random.Random(seed)
        self.preds: Tuple[Pos, ...] = tuple()
        self.n_preys = 1
        self.preys: Tuple[Pos, ...] = tuple()
        self.t = 0
        self.n_obstacles = 3
        self.obstacles: Tuple[Pos, ...] = tuple()


    def reset(self) -> StepResult:
        self.t = 0

        all_cells = [(r, c) for r in range(self.H) for c in range(self.W)]
        self.rng.shuffle(all_cells)

        needed = self.n_pred + self.n_preys + self.n_obstacles
        chosen = all_cells[:needed]

        self.preds = tuple(chosen[: self.n_pred])
        self.preys = tuple(chosen[self.n_pred : self.n_pred + self.n_preys])
        self.obstacles = tuple(chosen[self.n_pred + self.n_preys :])

        return StepResult(
            self.preds,
            self.preys,
            rewards={"pred": 0.0, "prey": 0.0},
            done=False,
            info={"t": self.t},
        )

    def _move_obstacles(self) -> Tuple[Pos, ...]:
        """
        Move obstacles randomly, obeying:
        - no overlap
        - no swaps
        - cannot enter predator/prey cells
        """
        current_obs = list(self.obstacles)
        occupied_start = set(self.preds) | set(self.preys) | set(current_obs)

        proposed = []
        for pos in current_obs:
            acts = self.valid_actions_from(pos)
            self.rng.shuffle(acts)

            moved = pos
            for a in acts:
                nxt = self.apply_action(pos, a)
                if nxt not in occupied_start:
                    moved = nxt
                    break
            proposed.append(moved)

        # prevent obstacle–obstacle overlap
        counts = {}
        for p in proposed:
            counts[p] = counts.get(p, 0) + 1

        resolved = []
        for i, p in enumerate(proposed):
            if counts[p] >= 2:
                resolved.append(current_obs[i])
            else:
                resolved.append(p)

        return tuple(resolved)


    def step(self, pred_actions: List[int], prey_actions: List[int]) -> StepResult:
        if len(pred_actions) != self.n_pred:
            raise ValueError(f"Expected {self.n_pred} predator actions, got {len(pred_actions)}")
        if len(prey_actions) != self.n_preys:
            raise ValueError(f"Expected {self.n_preys} prey actions, got {len(prey_actions)}")
        self._validate_actions(pred_actions + prey_actions)

        self.t += 1

        current_preds = list(self.preds)
        current_preys = list(self.preys)

        # Propose targets from SAME current state
        proposed_preds = [self.apply_action(current_preds[i], pred_actions[i]) for i in range(self.n_pred)]
        proposed_preys = [self.apply_action(current_preys[i], prey_actions[i]) for i in range(self.n_preys)]

        # Predators may move into a prey cell (capture), but not into other predators or obstacles
        new_preds = self._resolve_predators_no_swaps_no_overlap(current_preds, proposed_preds, current_preys[0] if current_preys else (0,0))

        # Resolve preys: no moving onto predators or obstacles or other prey; no prey-prey overlap; no swaps between preys.
        predator_cells_end = set(new_preds)
        predator_cells_start = set(current_preds)
        obstacle_cells = set(self.obstacles)

        # cells that preys cannot move into (we also block moving into predator-start to prevent swaps)
        blocked_base = predator_cells_end | predator_cells_start | obstacle_cells

        # Prevent prey-prey swaps/overlap: resolve simultaneously with "bounce to stay" on conflict
        # First, block moving into other preys' START cells 
        prey_start_set = set(current_preys)

        filtered_preys = []
        for i, tgt in enumerate(proposed_preys):
            if tgt in blocked_base:
                filtered_preys.append(current_preys[i])
            elif tgt in prey_start_set and tgt != current_preys[i]:
                # can't move into another prey's start cell (no swap)
                filtered_preys.append(current_preys[i])
            else:
                filtered_preys.append(tgt)

        # Now prevent two preys ending in the same cell
        counts: Dict[Pos, int] = {}
        for p in filtered_preys:
            counts[p] = counts.get(p, 0) + 1

        new_preys = current_preys[:]
        for i, tgt in enumerate(filtered_preys):
            if counts[tgt] >= 2:
                new_preys[i] = current_preys[i]
            else:
                new_preys[i] = tgt

        # Update state
        self.preds = tuple(new_preds)
        self.preys = tuple(new_preys)

        # Move obstacles after agent moves
        self.obstacles = self._move_obstacles()

        # Terminal conditions:
        # same-cell capture if ANY prey shares a cell with ANY predator
        captured_same_cell = any(prey in self.preds for prey in self.preys)
        captured_adj = self._captured_by_two_adjacent_preds()

        # Trapped: if ANY prey is trapped given predators+obstacles+other preys
        blocked_for_trap = set(self.preds) | set(self.obstacles) | set(self.preys)
        trapped = self._is_prey_trapped(blocked_for_trap)

        # Deadlock: nothing moved (preds and preys unchanged)
        deadlock = (tuple(current_preds) == self.preds) and (tuple(current_preys) == self.preys)

        done = captured_same_cell or captured_adj or trapped or deadlock

        rewards = {"pred": 0.0, "prey": 0.0}
        if done:
            rewards["pred"] = 1.0
            rewards["prey"] = -1.0

        info = {
            "t": self.t,
            "done": done,
            "done_reason": (
                "captured_same_cell" if captured_same_cell else
                "captured_adjacent_2plus" if captured_adj else
                "trapped" if trapped else
                "deadlock" if deadlock else None
            ),
            "pred_actions": pred_actions,
            "prey_actions": prey_actions,
            "pred_proposed": proposed_preds,
            "prey_proposed": proposed_preys,
        }
        return StepResult(self.preds, self.preys, rewards=rewards, done=done, info=info)


    def _resolve_predators_no_swaps_no_overlap(
        self,
        current_preds: List[Pos],
        proposed_preds: List[Pos],
        current_prey: Pos,
    ) -> List[Pos]:
        predator_start = set(current_preds)
        obstacle_cells = set(self.obstacles)

        filtered = []
        for i, tgt in enumerate(proposed_preds):
            # Block moving into other predators
            if tgt in predator_start and tgt != current_preds[i]:
                filtered.append(current_preds[i])
            # Block moving into obstacles
            elif tgt in obstacle_cells:
                filtered.append(current_preds[i])
            else:
                filtered.append(tgt)

        counts: Dict[Pos, int] = {}
        for tgt in filtered:
            counts[tgt] = counts.get(tgt, 0) + 1

        resolved = current_preds[:]
        for i, tgt in enumerate(filtered):
            resolved[i] = current_preds[i] if counts[tgt] >= 2 else tgt

        seen: Dict[Pos, int] = {}
        for i, pos in enumerate(resolved):
            if pos in seen:
                j = seen[pos]
                resolved[i] = current_preds[i]
                resolved[j] = current_preds[j]
            else:
                seen[pos] = i

        return resolved


    def _captured_by_two_adjacent_preds(self) -> bool:
        """Any prey is captured if >=2 predators are adjacent (including diagonals)."""
        for (pr, pc) in self.preys:
            adj = 0
            for (r, c) in self.preds:
                if max(abs(r - pr), abs(c - pc)) == 1 or (r == pr and c == pc):
                    adj += 1
                    if adj >= 2:
                        return True
        return False



    def _is_prey_trapped(self, blocked_cells: set[Pos]) -> bool:
        """
        Any prey is trapped if it has NO legal action (including stay) that leads to a cell not in blocked_cells.
        blocked_cells should include predators + obstacles + (optionally) other preys.
        """
        for prey_pos in self.preys:
            trapped_one = True
            for a in self.valid_actions_from(prey_pos):
                nxt = self.apply_action(prey_pos, a)
                if nxt not in blocked_cells:
                    trapped_one = False
                    break
            if trapped_one:
                return True
        return False


    def apply_action(self, pos: Pos, action: int) -> Pos:
        dr, dc = ACTION_DELTAS[action]
        r, c = pos
        nr, nc = r + dr, c + dc

        if self.border == "torus":
            return (nr % self.H, nc % self.W)

        # wall: clamp (blocked movement effectively stays on edge)
        nr = clamp(nr, 0, self.H - 1)
        nc = clamp(nc, 0, self.W - 1)
        return (nr, nc)

    def valid_actions_from(self, pos: Pos) -> List[int]:
        """
        For wall mode: only actions that actually change position OR stay, but we treat wall-blocked
        moves as invalid (excluded) so the prey's random policy is uniform over truly possible moves.
        For torus: all actions are valid.
        """
        if self.border == "torus":
            return [A_UP, A_RIGHT, A_DOWN, A_LEFT, A_STAY]

        valid = [A_STAY]
        r, c = pos
        if r > 0: valid.append(A_UP)
        if r < self.H - 1: valid.append(A_DOWN)
        if c > 0: valid.append(A_LEFT)
        if c < self.W - 1: valid.append(A_RIGHT)
        return valid

    def _validate_actions(self, actions: List[int]) -> None:
        for a in actions:
            if a not in ACTION_DELTAS:
                raise ValueError(f"Invalid action {a}. Use 0..4")

# ---------- Predator baseline (simple, not RL) ----------
def greedy_to_prey(pred: Pos, prey: Pos, rng: random.Random) -> int:
    """Simple greedy chase using Manhattan distance."""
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

# ---------- Prey policies ----------
class PreyPolicy:
    RANDOM_VALID = "random"
    FLEE_NEAREST = "flee"

def manhattan(a: Pos, b: Pos) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def torus_manhattan(a: Pos, b: Pos, H: int, W: int) -> int:
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    dr = min(dr, H - dr)
    dc = min(dc, W - dc)
    return dr + dc

def distance_to_nearest_pred(env: PredatorPreyEnv, pos: Pos) -> int:
    if env.border == "torus":
        return min(torus_manhattan(pos, p, env.H, env.W) for p in env.preds)
    return min(manhattan(pos, p) for p in env.preds)


def prey_action_random_valid(env: PredatorPreyEnv, prey_pos: Pos, rng: random.Random) -> int:
    acts = env.valid_actions_from(prey_pos)
    return rng.choice(acts)


def prey_action_flee_nearest(env: PredatorPreyEnv, prey_pos: Pos, rng: random.Random) -> int:
    acts = env.valid_actions_from(prey_pos)
    best_score = None
    best_actions: List[int] = []
    for a in acts:
        nxt = env.apply_action(prey_pos, a)
        score = distance_to_nearest_pred(env, nxt)
        if best_score is None or score > best_score:
            best_score = score
            best_actions = [a]
        elif score == best_score:
            best_actions.append(a)
    return rng.choice(best_actions) if best_actions else A_STAY


# ---------- Pygame UI ----------
def run():
    pygame.init()

    CELL = 60
    PAD = 30
    HUD_H = 110

    GRID_CHOICES = [6, 8, 10]
    grid_size = 8
    H = W = grid_size

    env = PredatorPreyEnv(height=H, width=W, n_predators=3, border="wall", seed=3)
    env.reset()

    WIDTH = W * CELL + PAD * 2
    HEIGHT = H * CELL + PAD * 2 + HUD_H
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption(f"Predator–Prey Gridworld ({H}x{W})")

    font = pygame.font.SysFont(None, 24)
    font_big = pygame.font.SysFont(None, 30)
    clock = pygame.time.Clock()

    rng = random.Random(3)
    paused = False
    steps_per_second = 2

    prey_policy = PreyPolicy.RANDOM_VALID
    pred_mode = PredatorMode.GREEDY  # start default (or RANDOM / QLEARNED)
    pred_controller = PredatorController(mode=pred_mode, seed=3, qtables_path="qtables.npz")


    def toggle_border():
        env.border = "torus" if env.border == "wall" else "wall"

    def toggle_prey_policy():
        nonlocal prey_policy
        prey_policy = PreyPolicy.FLEE_NEAREST if prey_policy == PreyPolicy.RANDOM_VALID else PreyPolicy.RANDOM_VALID

    def toggle_predator_policy():
        nonlocal pred_mode
        if pred_mode == PredatorMode.GREEDY:
            pred_mode = PredatorMode.RANDOM
        elif pred_mode == PredatorMode.RANDOM:
            pred_mode = PredatorMode.QLEARNED
        else:
            pred_mode = PredatorMode.GREEDY
        pred_controller.set_mode(pred_mode)

    def rebuild_env(new_size: int):
        nonlocal env, H, W, WIDTH, HEIGHT, screen, grid_size, pred_controller, pred_mode

        grid_size = new_size
        H = W = grid_size

        # keep current settings
        current_border = env.border
        current_n_preys = env.n_preys

        env = PredatorPreyEnv(height=H, width=W, n_predators=3, border=current_border, seed=3)
        env.n_preys = current_n_preys
        env.reset()

        WIDTH = W * CELL + PAD * 2
        HEIGHT = H * CELL + PAD * 2 + HUD_H
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption(f"Predator–Prey Gridworld ({H}x{W})")

        # learned Q-tables usually won't match new grid sizes
        # so avoid crashes / nonsense by forcing non-Q mode when grid changes
        if pred_mode == PredatorMode.QLEARNED:
            pred_mode = PredatorMode.GREEDY
            pred_controller.set_mode(pred_mode)

    def toggle_grid_size():
        i = GRID_CHOICES.index(grid_size)
        nxt = GRID_CHOICES[(i + 1) % len(GRID_CHOICES)]
        rebuild_env(nxt)


    def draw():
        screen.fill((245, 245, 245))

        # Draw grid
        for r in range(H):
            for c in range(W):
                rect = pygame.Rect(PAD + c * CELL, PAD + r * CELL, CELL, CELL)
                pygame.draw.rect(screen, (220, 220, 220), rect, 1)

        # Draw obstacles
        for (r, c) in env.obstacles:
            rect = pygame.Rect(PAD + c * CELL, PAD + r * CELL, CELL, CELL)
            pygame.draw.rect(screen, (90, 90, 90), rect.inflate(-10, -10), border_radius=6)

        # Draw prey
        for (pr, pc) in env.preys:
            prey_rect = pygame.Rect(PAD + pc * CELL, PAD + pr * CELL, CELL, CELL)
            pygame.draw.ellipse(screen, (40, 160, 60), prey_rect.inflate(-14, -14))


        # Draw predators
        for i, (r, c) in enumerate(env.preds):
            rect = pygame.Rect(PAD + c * CELL, PAD + r * CELL, CELL, CELL)
            pygame.draw.rect(screen, (200, 50, 50), rect.inflate(-14, -14), border_radius=12)
            label = font.render("X" if i == 0 else str(i), True, (255, 255, 255))
            screen.blit(label, (rect.x + 10, rect.y + 8))

        # HUD background
        hud_top = PAD + H * CELL + 10
        pygame.draw.rect(screen, (235, 235, 235), pygame.Rect(0, hud_top - 10, WIDTH, HUD_H))

        # HUD text
        status = "PAUSED" if paused else "RUNNING"
        txt1 = f"t={env.t}   status={status}"
        txt2 = f"grid (G): {H}x{W}   border (B): {env.border}   prey policy (P): {prey_policy}"
        txt3 = f"pred policy (O): {pred_mode}   #preys (N): {env.n_preys}"
        txt4 = "SPACE: pause/resume   R: reset   G: grid   ESC: quit"


        line_y = hud_top
        line_gap = 24  # vertical spacing between lines

        screen.blit(font_big.render(txt1, True, (20, 20, 20)), (PAD, line_y))
        screen.blit(font.render(txt2, True, (20, 20, 20)), (PAD, line_y + line_gap))
        screen.blit(font.render(txt3, True, (20, 20, 20)), (PAD, line_y + 2 * line_gap))
        screen.blit(font.render(txt4, True, (20, 20, 20)), (PAD, line_y + 3 * line_gap))

        pygame.display.flip()

    # Simple stepping timer
    accum = 0.0
    last_ticks = pygame.time.get_ticks()

    running = True
    while running:
        clock.tick(60)

        # Events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    env.reset()
                elif event.key == pygame.K_b:
                    toggle_border()
                elif event.key == pygame.K_p:
                    toggle_prey_policy()
                elif event.key == pygame.K_n:
                    env.n_preys = 2 if env.n_preys == 1 else 1
                    env.reset()
                elif event.key == pygame.K_o:
                    toggle_predator_policy()
                elif event.key == pygame.K_g:
                    toggle_grid_size()




        # Step simulation
        now = pygame.time.get_ticks()
        dt = (now - last_ticks) / 1000.0
        last_ticks = now
        if not paused:
            accum += dt
            step_period = 1.0 / steps_per_second
            while accum >= step_period:
                accum -= step_period

                # Predators: simple greedy chase baseline (not RL)
                target_prey = env.preys[0]
                # pred_actions = [greedy_to_prey(p, target_prey, rng) for p in env.preds]
                pred_actions = pred_controller.act_all(env)


                # Prey: chosen policy
                prey_actions = []
                for prey_pos in env.preys:
                    if prey_policy == PreyPolicy.RANDOM_VALID:
                        prey_actions.append(prey_action_random_valid(env, prey_pos, rng))
                    else:
                        prey_actions.append(prey_action_flee_nearest(env, prey_pos, rng))

                res = env.step(pred_actions, prey_actions)


                # Auto-reset after capture to keep animation going
                if res.done:
                    env.reset()

        draw()

    pygame.quit()

if __name__ == "__main__":
    run()
