from datetime import datetime
import csv
import random
import matplotlib.pyplot as plt
from main import PredatorPreyEnv, prey_action_flee_nearest
from AI import train_independent_q, save_qtables, PredatorController, PredatorMode
import argparse


# Choose: "random", "flee", or "curriculum"
PREY_POLICY = "curriculum"

# Training settings
EPISODES = 500_000
MAX_STEPS = 150
STEP_PENALTY = -0.01
SEED = 3

# Plot smoothing
WINDOW = 2000

def random_prey_policy(env, rng: random.Random):
    return [rng.choice(env.valid_actions_from(p)) for p in env.preys]

def flee_prey_policy(env, rng: random.Random):
    return [prey_action_flee_nearest(env, p, rng) for p in env.preys]


def make_curriculum_policy(total_episodes: int):
    counter = {"ep": 0}

    def policy(env, rng: random.Random):
        ep = counter["ep"]
        counter["ep"] += 1

        if ep < int(0.6 * total_episodes):
            return [rng.choice(env.valid_actions_from(p)) for p in env.preys]
        else:
            return [prey_action_flee_nearest(env, p, rng) for p in env.preys]

    return policy


def evaluate_controller(env, controller, prey_policy_fn, episodes, max_steps, step_penalty, seed):
    rng = random.Random(seed)
    history = []

    for ep in range(episodes):
        env.reset()
        done = False
        ep_return = 0.0
        done_reason = "timeout"

        for t in range(max_steps):
            pred_actions = controller.act_all(env)
            prey_actions = prey_policy_fn(env, rng)
            res = env.step(pred_actions, prey_actions)

            done = res.done
            r = float(res.rewards["pred"])
            if not done:
                r += step_penalty
            ep_return += r

            if done:
                done_reason = res.info.get("done_reason", "captured_unknown")
                break

        history.append({
            "episode": ep,
            "captured": int(done),
            "steps": (t + 1),
            "ep_return": float(ep_return),
            "done_reason": done_reason,
            "eps": 0.0,
            "alpha": 0.0, 
        })

    return history

def moving_avg(x, window: int):
    out = []
    s = 0.0
    q = []
    for v in x:
        q.append(v)
        s += v
        if len(q) > window:
            s -= q.pop(0)
        out.append(s / len(q))
    return out


def save_history_csv(history, path: str):
    if not history:
        raise ValueError("Empty history.")
    keys = list(history[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(history)


def plot_history(history, out_prefix: str, window: int = 2000):
    ep = [h["episode"] for h in history]
    captured = [h["captured"] for h in history]
    steps = [h["steps"] for h in history]
    ep_return = [h["ep_return"] for h in history]
    eps = [h["eps"] for h in history]
    alpha = [h["alpha"] for h in history]

    # 1) capture rate
    cap_ma = moving_avg(captured, window)
    plt.figure()
    plt.plot(ep, cap_ma)
    plt.xlabel("Episode")
    plt.ylabel(f"Capture rate (moving avg, window={window})")
    plt.title("Capture rate")
    plt.savefig(f"{out_prefix}_capture_rate.png", dpi=150)

    # 2) steps-to-capture
    cap_steps_ep = [ep[i] for i in range(len(ep)) if captured[i] == 1]
    cap_steps = [steps[i] for i in range(len(ep)) if captured[i] == 1]

    if len(cap_steps) > 0:
        cap_steps_ma = moving_avg(cap_steps, max(50, window // 20))  # smaller window since fewer points
        plt.figure()
        plt.scatter(cap_steps_ep, cap_steps, s=6)
        plt.plot(cap_steps_ep, cap_steps_ma)
        plt.xlabel("Episode")
        plt.ylabel("Steps to capture")
        plt.title("Steps to capture (captured episodes only)")
        plt.savefig(f"{out_prefix}_steps_to_capture.png", dpi=150)
    else:
        print("Warning: No captures at all; skipping steps-to-capture plot.")

    # 3) average episode return
    ret_ma = moving_avg(ep_return, window)
    plt.figure()
    plt.plot(ep, ret_ma)
    plt.xlabel("Episode")
    plt.ylabel(f"Avg episode return (moving avg, window={window})")
    plt.title("Episode return")
    plt.savefig(f"{out_prefix}_avg_return.png", dpi=150)

    # 4) eps and alpha
    plt.figure()
    plt.plot(ep, eps)
    plt.xlabel("Episode")
    plt.ylabel("Epsilon")
    plt.title("Epsilon decay")
    plt.savefig(f"{out_prefix}_epsilon.png", dpi=150)

    plt.figure()
    plt.plot(ep, alpha)
    plt.xlabel("Episode")
    plt.ylabel("Alpha")
    plt.title("Alpha decay")
    plt.savefig(f"{out_prefix}_alpha.png", dpi=150)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["iq", "greedy", "random", "qlearned"], default="iq")
    p.add_argument("--episodes", type=int, default=EPISODES)
    p.add_argument("--max_steps", type=int, default=MAX_STEPS)
    p.add_argument("--step_penalty", type=float, default=STEP_PENALTY)
    p.add_argument("--seed", type=int, default=SEED)

    p.add_argument("--grid", type=int, default=6)              # square grid: 6 -> 6x6
    p.add_argument("--pred", type=int, default=2)
    p.add_argument("--prey", choices=["random", "flee", "curriculum"], default=PREY_POLICY)
    
    p.add_argument("--border", choices=["wall", "torus"], default="torus")

    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--qtables", type=str, default="qtables.npz", help="path for loading qlearned or saving iq")

    args = p.parse_args()

    env = PredatorPreyEnv(height=args.grid, width=args.grid, n_predators=args.pred, border=args.border, seed=2)
    env.n_preys = 2

    env.reset()

    # Pick prey policy function
    if args.prey == "random":
        prey_policy_fn = random_prey_policy
    elif args.prey == "flee":
        prey_policy_fn = flee_prey_policy
    else:
        prey_policy_fn = make_curriculum_policy(args.episodes)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{args.border}_{env.n_preys}prey_{args.grid}x{args.grid}_{args.prey}_{args.algo}_pred{args.pred}_seed{args.seed}_{stamp}"

    # ----------------- EVAL ONLY -----------------
    if args.eval_only:
        if args.algo == "iq":
            raise ValueError("eval_only with algo=iq doesn't make sense (iq is training). Use greedy/random/qlearned.")

        if args.algo == "greedy":
            ctrl = PredatorController(mode=PredatorMode.GREEDY, seed=args.seed)
        elif args.algo == "random":
            ctrl = PredatorController(mode=PredatorMode.RANDOM, seed=args.seed)
        else:
            ctrl = PredatorController(mode=PredatorMode.QLEARNED, seed=args.seed, qtables_path=args.qtables)

        history = evaluate_controller(
            env, ctrl, prey_policy_fn,
            episodes=args.episodes,
            max_steps=args.max_steps,
            step_penalty=args.step_penalty,
            seed=args.seed,
        )

        hist_path = f"history_{base}.csv"
        save_history_csv(history, hist_path)
        print("Saved:", hist_path)

        plot_history(history, out_prefix=f"plot_{base}", window=min(WINDOW, max(10, args.episodes // 10)))
        print("Saved plots with prefix:", f"plot_{base}")
        return

    # ----------------- TRAIN IQ -----------------
    if args.algo != "iq":
        raise ValueError("Training is only implemented for algo=iq. Use --eval_only for greedy/random/qlearned.")

    agents, history = train_independent_q(
        env,
        episodes=args.episodes,
        max_steps=args.max_steps,
        step_penalty=args.step_penalty,
        seed=args.seed,
        prey_policy_fn=prey_policy_fn,
    )

    # Save Q tables
    q_path = args.qtables if args.qtables != "qtables.npz" else f"qtables_{base}.npz"
    save_qtables(agents, q_path)
    print("Saved:", q_path)

    # Save history
    hist_path = f"history_{base}.csv"
    save_history_csv(history, hist_path)
    print("Saved:", hist_path)

    # Plots
    plot_history(history, out_prefix=f"plot_{base}", window=WINDOW)
    print("Saved plots with prefix:", f"plot_{base}")


if __name__ == "__main__":
    main()

