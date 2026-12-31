import os
import sys
import json
import numpy as np
import torch
import matplotlib.pyplot as plt

from envs.crn_env import CognitiveRadioEnv
from models.actor import Actor

ACTION_DIM = 2   # [u, rho]


# ----------------------------------------------------------------------------
# Các chính sách baseline (hành động mỗi SU = [u, rho])
# ----------------------------------------------------------------------------
def select_random_actions(num_su: int, rng):
    """Baseline Random: u và rho ngẫu nhiên (dùng rng riêng để không làm lệch kênh truyền)."""
    return [np.array([rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0)], dtype=np.float32) for _ in range(num_su)]


def select_fixed_actions(num_su: int, u: float = 0.5, rho: float = 0.5):
    """Baseline Fixed: hành động cố định không đổi theo trạng thái."""
    return [np.array([u, rho], dtype=np.float32) for _ in range(num_su)]


def select_threshold_actions(states, tau: float, rho0: float = 0.5):
    """Baseline Heuristic + ngưỡng kênh (không học, phân tán): u = 1 nếu kênh trực tiếp g_st_sr (quan sát số 5,
    index 4) lớn hơn tau, ngược lại im lặng (u = 0). tau = 0 chính là Heuristic u = 1 cho mọi SU."""
    return [np.array([1.0 if float(s[4]) > tau else 0.0, rho0], dtype=np.float32) for s in states]


# ----------------------------------------------------------------------------
# Vòng đánh giá
# ----------------------------------------------------------------------------
def run_policy_episodes(env, num_eval_episodes: int, action_fn, seed: int = 42):
    """Chạy đánh giá một chính sách và thu thập chỉ số.
    Mỗi policy được chạy với CÙNG chuỗi kênh truyền (seed giống nhau) để so sánh công bằng.
    Throughput hợp lệ = tổng data rate chỉ của các lượt truyền thỏa ràng buộc (reward dương)."""
    np.random.seed(seed)
    num_su = env.N_SU
    ep_rewards, ep_valid, ep_total, ep_pu, ep_energy, ep_active, ep_rho = [], [], [], [], [], [], []

    for _ in range(num_eval_episodes):
        states = env.reset()          # [num_su, state_dim]
        done = False
        total_reward = valid_thr = total_thr = 0.0
        pu_viol = energy_viol = 0
        active = 0
        rho_sum = 0.0
        t_step = 0

        while not done:
            actions = action_fn(states)
            next_states, _, global_reward, done = env.step(actions, t_step)

            total_reward += float(global_reward)
            total_thr += float(np.sum(env.data_rate[t_step]))
            valid_thr += float(np.sum(np.maximum(env.personal_reward[t_step], 0.0)))

            threshold = env.I_pr1 if t_step < env.A else env.I_pr2
            pu_viol += int(np.sum(env.noise_to_PU[t_step] > threshold))
            energy_viol += int(np.sum(env.energy_used[t_step] > env.C[t_step]))
            active += int(np.sum(env.u[t_step] > 0.05))
            rho_sum += float(np.sum(env.rho[t_step]))

            states = next_states
            t_step += 1

        slots = max(1, t_step * num_su)
        ep_rewards.append(total_reward)
        ep_valid.append(valid_thr)
        ep_total.append(total_thr)
        ep_pu.append(pu_viol / slots)
        ep_energy.append(energy_viol / slots)
        ep_active.append(active / slots)
        ep_rho.append(rho_sum / slots)

    return {
        "mean_reward": float(np.mean(ep_rewards)),
        "std_reward": float(np.std(ep_rewards)),
        "mean_valid_throughput": float(np.mean(ep_valid)),
        "std_valid_throughput": float(np.std(ep_valid)),
        "mean_total_throughput": float(np.mean(ep_total)),
        "pu_viol": float(np.mean(ep_pu)) * 100.0,
        "energy_viol": float(np.mean(ep_energy)) * 100.0,
        "active_rate": float(np.mean(ep_active)) * 100.0,
        "mean_rho": float(np.mean(ep_rho)),
    }


def tune_threshold(env, taus=(0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5), episodes: int = 30, seed: int = 123):
    """Chọn tau tốt nhất bằng seed RIÊNG (khác seed đánh giá) để baseline không 'nhìn thấy' dữ liệu đánh giá."""
    best_tau, best_r = taus[0], -1e18
    for tau in taus:
        r = run_policy_episodes(env, episodes, lambda s: select_threshold_actions(s, tau), seed)["mean_reward"]
        if r > best_r:
            best_tau, best_r = tau, r
    return best_tau


def plot_comparison(results_by_algo: dict, save_path: str = "plots/comparison.png"):
    """Vẽ biểu đồ cột so sánh MASAC và các baseline."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    algos = list(results_by_algo.keys())

    metrics = [
        ("mean_reward", "Mean Episode Reward"),
        ("mean_valid_throughput", "Mean Valid Throughput"),
        ("active_rate", "SU-slots transmitting (u > 0.05) (%)"),
        ("mean_rho", "Mean rho"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.flatten()

    for ax, (key, title) in zip(axes, metrics):
        vals = [results_by_algo[a][key] for a in algos]
        bars = ax.bar(range(len(algos)), vals, width=0.5)
        ax.set_xticks(range(len(algos)))
        ax.set_xticklabels(algos, rotation=18, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9)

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
    if cfg and int(cfg.get("action_dim", 3)) != ACTION_DIM:
        raise ValueError("Model này huấn luyện với action_dim khác (cũ: [k, P, rho]). Cần huấn luyện lại với [u, rho].")
    if num_su is None:
        num_su = int(cfg.get("num_su", 5))
        print(f"num_su = {num_su} ({'đọc từ config.json' if cfg else 'mặc định, không có config.json'})")
    elif cfg and int(cfg["num_su"]) != num_su:
        raise ValueError(f"num_su={num_su} không khớp config.json của model ({cfg['num_su']} SU)")

    torch.manual_seed(seed)
    device = torch.device("cpu")
    state_dim = 10   # phải khớp với train.py / CognitiveRadioEnv.OBS_DIM

    env = CognitiveRadioEnv(num_su=num_su, state_dim=state_dim)
    action_low = [0.0, 0.0]
    action_high = [1.0, 1.0]

    # Nạp trọng số MASAC Actors
    actors = []
    for i in range(num_su):
        actor = Actor(state_dim=state_dim, action_dim=ACTION_DIM, action_low=action_low, action_high=action_high).to(device)
        actor.load_state_dict(torch.load(f"{model_dir}/actor_su_{i}.pth", map_location=device))
        actor.eval()
        actors.append(actor)

    def masac_policy(states):
        acts = []
        with torch.no_grad():
            for i, actor in enumerate(actors):
                raw_act = actor.select_action(states[i])   # states[i]: numpy [state_dim], chính sách tất định (mean)
                acts.append(np.asarray(raw_act, dtype=np.float32).reshape(-1).copy())
        return acts

    rand_rng = np.random.RandomState(seed + 1)
    tau = tune_threshold(env)
    print(f"Heuristic + ngưỡng kênh: tau = {tau} (chọn bằng seed riêng)")

    results = {
        "MASAC": run_policy_episodes(env, num_eval_episodes, masac_policy, seed),
        "Fixed (u=0.5, rho=0.5)": run_policy_episodes(
            env, num_eval_episodes, lambda s: select_fixed_actions(num_su, 0.5, 0.5), seed),
        "Heuristic (u=1, rho=0.5)": run_policy_episodes(
            env, num_eval_episodes, lambda s: select_fixed_actions(num_su, 1.0, 0.5), seed),
        f"Heuristic + threshold (tau={tau})": run_policy_episodes(
            env, num_eval_episodes, lambda s: select_threshold_actions(s, tau), seed),
        "Random": run_policy_episodes(
            env, num_eval_episodes, lambda s: select_random_actions(num_su, rand_rng), seed),
    }

    print(f"\n=== BẢNG SO SÁNH ({num_eval_episodes} episodes, N_SU={num_su}) ===")
    for name, res in results.items():
        print(
            f"[{name}] "
            f"Reward: {res['mean_reward']:.2f} ± {res['std_reward']:.2f} | "
            f"Valid thr: {res['mean_valid_throughput']:.2f} | "
            f"Total thr: {res['mean_total_throughput']:.2f} | "
            f"Transmitting: {res['active_rate']:.1f}% | rho: {res['mean_rho']:.2f} | "
            f"PU viol: {res['pu_viol']:.2f}% | Energy viol: {res['energy_viol']:.2f}%"
        )

    tag = os.path.basename(os.path.normpath(model_dir))
    plot_comparison(results, save_path=f"plots/comparison_{tag}.png")
    return results


if __name__ == "__main__":
    # python evaluate.py [model_dir] [num_su]   ví dụ: python evaluate.py saved_models/final_seed0 10
    model_dir = sys.argv[1] if len(sys.argv) > 1 else "saved_models/final"
    num_su = int(sys.argv[2]) if len(sys.argv) > 2 else None   # None: đọc từ config.json
    evaluate_all(num_su=num_su, num_eval_episodes=100, model_dir=model_dir)