import os
import sys
import json
import numpy as np
import torch
import matplotlib.pyplot as plt

from envs.crn_env import CognitiveRadioEnv
from models.actor import Actor


def select_random_actions(num_su: int, p_max: float, rng):
    """Baseline 1: Hành động ngẫu nhiên cho từng SU (dùng rng riêng để không làm lệch kênh truyền)."""
    actions = []
    for _ in range(num_su):
        k = float(rng.choice([0.0, 1.0]))
        p_st = float(rng.uniform(0.0, p_max))
        rho = float(rng.uniform(0.0, 1.0))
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


def select_heuristic_actions(states, i_pr1, i_pr2, p_max, rho0=0.5):
    """Baseline 3 (tham chiếu mạnh, không học): mỗi SU chỉ dùng quan sát cục bộ của chính nó.
    k=0, rho=rho0, công suất hiệu dụng Pe = min(C, ngưỡng_PU / g_st_pr, (1-rho0)*P_max):
    luôn thỏa ràng buộc năng lượng và nhiễu PU. Quan sát: [1]=C, [6]=g_st_pr1, [7]=g_st_pr2, [8]=v (pha PU)."""
    actions = []
    for s in states:
        C, g_pr1, g_pr2, v = float(s[1]), float(s[6]), float(s[7]), float(s[8])
        thr, g_pr = (i_pr1, g_pr1) if v > 0.5 else (i_pr2, g_pr2)
        # hệ số 0.999 chừa biên cho sai số làm tròn float32 của hành động (nếu không, Pe có thể vượt C hoặc ngưỡng PU ~1e-8)
        pe = 0.999 * min(C, thr / max(g_pr, 1e-9), (1.0 - rho0) * p_max)
        actions.append(np.array([0.0, pe / (1.0 - rho0), rho0], dtype=np.float32))
    return actions


def run_policy_episodes(env, num_eval_episodes: int, action_fn, seed: int = 42):
    """Chạy đánh giá một chính sách trên num_eval_episodes và thu thập chỉ số.
    Mỗi policy được chạy với CÙNG chuỗi kênh truyền (seed giống nhau) để so sánh công bằng."""
    np.random.seed(seed)
    num_su = env.N_SU
    ep_rewards = []
    ep_throughputs = []
    ep_interference_rates = []
    ep_energy_rates = []

    for _ in range(num_eval_episodes):
        states = env.reset()          # [num_su, state_dim]
        done = False

        total_reward = 0.0
        total_throughput = 0.0
        interference_viol = 0
        energy_viol = 0
        t_step = 0

        while not done:
            actions = action_fn(states)
            next_states, _, global_reward, done = env.step(actions, t_step)

            total_reward += float(global_reward)
            total_throughput += float(np.sum(env.data_rate[t_step]))

            threshold = env.I_pr1 if t_step < env.A else env.I_pr2
            for i in range(num_su):
                if env.noise_to_PU[t_step][i] > threshold:
                    interference_viol += 1
                if env.energy_used[t_step][i] > env.C[t_step][i]:
                    energy_viol += 1

            states = next_states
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
    num_su=None,
    num_eval_episodes: int = 100,
    model_dir: str = "saved_models/final",
    seed: int = 42,
):
    cfg_path = os.path.join(model_dir, "config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    if num_su is None:
        num_su = int(cfg.get("num_su", 5))
        print(f"num_su = {num_su} ({'đọc từ config.json' if cfg else 'mặc định, không có config.json'})")
    elif cfg and int(cfg["num_su"]) != num_su:
        raise ValueError(f"num_su={num_su} không khớp config.json của model ({cfg['num_su']} SU)")
    torch.manual_seed(seed)
    device = torch.device("cpu")
    state_dim = 10   # phải khớp với train.py / CognitiveRadioEnv.OBS_DIM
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

    def masac_policy(states):
        acts = []
        with torch.no_grad():
            for i, actor in enumerate(actors):
                raw_act = actor.select_action(states[i])   # states[i]: numpy [state_dim], chính sách tất định (mean)
                act_np = np.asarray(raw_act, dtype=np.float32).reshape(-1).copy()
                act_np[0] = 1.0 if act_np[0] > 0.5 else 0.0
                acts.append(act_np)
        return acts

    rand_rng = np.random.RandomState(seed + 1)

    results = {
        "MASAC": run_policy_episodes(env, num_eval_episodes, masac_policy, seed),
        "Fixed (0.5P, 0.5rho)": run_policy_episodes(
            env, num_eval_episodes,
            lambda s: select_fixed_actions(num_su, env.P_max, 0.0, 0.5, 0.5), seed),
        "Heuristic (CSI-aware)": run_policy_episodes(
            env, num_eval_episodes,
            lambda s: select_heuristic_actions(s, env.I_pr1, env.I_pr2, env.P_max), seed),
        "Random": run_policy_episodes(
            env, num_eval_episodes,
            lambda s: select_random_actions(num_su, env.P_max, rand_rng), seed),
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

    # Mỗi model_dir (mỗi seed) lưu ảnh riêng, không ghi đè lên nhau
    tag = os.path.basename(os.path.normpath(model_dir))
    plot_comparison(results, save_path=f"plots/comparison_{tag}.png")
    return results


if __name__ == "__main__":
    # python evaluate.py [model_dir] [num_su]   ví dụ: python evaluate.py saved_models/final_seed0 10
    model_dir = sys.argv[1] if len(sys.argv) > 1 else "saved_models/final"
    num_su = int(sys.argv[2]) if len(sys.argv) > 2 else None   # None: đọc từ config.json
    evaluate_all(num_su=num_su, num_eval_episodes=100, model_dir=model_dir)