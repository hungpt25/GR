import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from envs.crn_env import CognitiveRadioEnv
from models.actor import Actor  # Đổi cho khớp với file Actor của bạn


def select_random_actions(num_su: int, p_max: float):
    """Baseline 1: Hành động ngẫu nhiên cho từng SU."""
    actions = []
    for _ in range(num_su):
        k = float(np.random.choice([0.0, 1.0]))
        p_st = float(np.random.uniform(0.0, p_max))
        rho = float(np.random.uniform(0.0, 1.0))
        actions.append(np.array([k, p_st, rho], dtype=np.float32))
    return actions


def select_fixed_actions(num_su: int, p_max: float, k_val=0.0, p_ratio=0.5, rho_val=0.5):
    """Baseline 2: Hành động cố định không đổi theo trạng thái."""
    actions = []
    for _ in range(num_su):
        k = float(k_val)
        p_st = float(p_ratio * p_max)
        rho = float(rho_val)
        actions.append(np.array([k, p_st, rho], dtype=np.float32))
    return actions


def run_policy_episodes(env, num_eval_episodes: int, action_fn):
    """Chạy đánh giá một chính sách trên num_eval_episodes và thu thập chỉ số."""
    num_su = env.N_SU
    ep_rewards = []
    ep_throughputs = []
    ep_interference_rates = []
    ep_energy_rates = []

    for _ in range(num_eval_episodes):
        init_states = env.reset()
        local_states = init_states[:-1]
        done = False

        total_reward = 0.0
        total_throughput = 0.0
        interference_viol = 0
        energy_viol = 0
        t_step = 0

        powers = np.random.uniform(0.0, env.P_max, size=env.N)

        while not done:
            actions = action_fn(local_states)
            next_states, _, global_reward, done = env.step(
                actions, t_step, float(powers[t_step])
            )

            total_reward += float(global_reward)
            total_throughput += float(np.sum(env.data_rate[t_step]))

            threshold = env.I_pr1 if t_step < 11 else env.I_pr2
            for i in range(num_su):
                if env.noise_to_PU[t_step][i] > threshold:
                    interference_viol += 1
                if env.energy_used[t_step][i] > env.C[t_step][i]:
                    energy_viol += 1

            local_states = next_states[:-1]
            t_step += 1

        total_slots = max(1, t_step * num_su)
        ep_rewards.append(total_reward)
        ep_throughputs.append(total_throughput)
        ep_interference_rates.append(interference_viol / total_slots)
        ep_energy_rates.append(energy_viol / total_slots)

    return {
        "mean_reward": float(np.mean(ep_rewards)),
        "std_reward": float(np.std(ep_rewards)),
        "mean_throughput": float(np.mean(ep_throughputs)),
        "std_throughput": float(np.std(ep_throughputs)),
        "interference_rate": float(np.mean(ep_interference_rates)) * 100.0,
        "energy_rate": float(np.mean(ep_energy_rates)) * 100.0,
    }


def plot_comparison(results_by_algo: dict, save_path: str = "plots/comparison.png"):
    """Vẽ biểu đồ cột so sánh MASAC và các Baseline."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    algos = list(results_by_algo.keys())

    metrics = [
        ("mean_reward", "Mean Episode Reward"),
        ("mean_throughput", "Mean Total Throughput"),
        ("interference_rate", "PU Interference Violation (%)"),
        ("energy_rate", "Energy Violation (%)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.flatten()

    for ax, (key, title) in zip(axes, metrics):
        vals = [results_by_algo[a][key] for a in algos]
        bars = ax.bar(algos, vals, width=0.5)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"\nĐã lưu biểu đồ so sánh tại: {save_path}")


def evaluate_all(
    num_su: int = 5,
    num_eval_episodes: int = 100,
    model_dir: str = "saved_models/final",
    seed: int = 42,
):
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    state_dim = 8
    action_dim = 3

    env = CognitiveRadioEnv(num_su=num_su, state_dim=state_dim)
    action_low = [0.0, 0.0, 0.0]
    action_high = [1.0, env.P_max, 1.0] 

    # Nạp trọng số MASAC Actors
    actors = []
    for i in range(num_su):
        actor = Actor(state_dim=state_dim, action_dim=action_dim, action_low=action_low, action_high=action_high).to(device)
        actor.load_state_dict(torch.load(f"{model_dir}/actor_su_{i}.pth", map_location=device))
        actor.eval()
        actors.append(actor)

    def masac_policy(local_states):
        acts = []
        with torch.no_grad():
            for i, actor in enumerate(actors):
                state_t = torch.as_tensor(local_states[i], dtype=torch.float32, device=device).unsqueeze(0)
                raw_act = actor.select_action(state_t)
                act_np = np.asarray(raw_act, dtype=np.float32).reshape(-1).copy()
                act_np[0] = 1.0 if act_np[0] >= 0.5 else 0.0
                acts.append(act_np)
        return acts

    results = {
        "MASAC": run_policy_episodes(
            env, num_eval_episodes, masac_policy
        ),
        "Fixed (0.5P, 0.5rho)": run_policy_episodes(
            env, num_eval_episodes, lambda s: select_fixed_actions(num_su, 1, 0.0, 0.5, 0.5)
        ),
        "Random": run_policy_episodes(
            env, num_eval_episodes, lambda s: select_random_actions(num_su, 1)
        ),
    }

    print(f"\n=== BẢNG SO SÁNH ({num_eval_episodes} episodes, N_SU={num_su}) ===")
    for name, res in results.items():
        print(
            f"[{name}] "
            f"Reward: {res['mean_reward']:.2f} ± {res['std_reward']:.2f} | "
            f"Throughput: {res['mean_throughput']:.2f} | "
            f"PU Viol: {res['interference_rate']:.2f}% | "
            f"Energy Viol: {res['energy_rate']:.2f}%"
        )

    plot_comparison(results)
    return results


if __name__ == "__main__":
    evaluate_all(num_su=5, num_eval_episodes=100, model_dir="saved_models/final")