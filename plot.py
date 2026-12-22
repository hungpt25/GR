import argparse
import os
import matplotlib.pyplot as plt
import numpy as np


# ----------------------------------------------------------------------------
# Tiện ích
# ----------------------------------------------------------------------------
def moving_average(data: np.ndarray, window: int = 100) -> np.ndarray:
  if len(data) < window:
    return data
  kernel = np.ones(window, dtype=np.float64) / window
  return np.convolve(data, kernel, mode="valid")


def load_runs(paths):
  """Đọc nhiều file .npz (mỗi file là một seed)."""
  return [np.load(p) for p in paths]


def stack_key(runs, key):
  """Ghép một key của tất cả seed thành mảng (S, E, ...). Cắt về cùng độ dài ngắn nhất.
  Trả về None nếu có seed thiếu key này."""
  if not all(key in r for r in runs):
    return None
  arrs = [r[key] for r in runs]
  n = min(len(a) for a in arrs)
  return np.stack([a[:n] for a in arrs], axis=0)


def ma_runs(x: np.ndarray, window: int):
  """MA cho từng seed. x: (S, E). Trả về (mảng MA, offset) với offset = chỉ số episode đầu tiên của MA."""
  if x.shape[1] < window:
    return x, 0
  return np.stack([moving_average(row, window) for row in x], axis=0), window - 1


def first_update_episode(critic_loss: np.ndarray) -> int:
  """Episode đầu tiên có cập nhật mạng (trước đó critic_loss = 0 vì buffer chưa đủ mẫu)."""
  pos = critic_loss.mean(axis=0) > 0
  return int(np.argmax(pos)) if pos.any() else 0


def _plot_band(ax, episodes, runs, label, window, color=None, linestyle="-",
               linewidth=1.8, show_raw=False):
  """Vẽ mean (và dải ± std nếu có >= 2 seed) của MA. runs: (S, E)."""
  num_seeds = runs.shape[0]
  if show_raw and num_seeds == 1:
    ax.plot(episodes, runs[0], color=color, alpha=0.18, linewidth=0.9)

  ma, off = ma_runs(runs, window)
  x = episodes[off:]
  mean = ma.mean(axis=0)
  name = f"{label} (MA-{window})" if ma.shape[1] != runs.shape[1] or window == 1 else label
  line, = ax.plot(x, mean, color=color, linestyle=linestyle, linewidth=linewidth, label=name)
  if num_seeds > 1:
    std = ma.std(axis=0)
    ax.fill_between(x, mean - std, mean + std, color=line.get_color(), alpha=0.18, linewidth=0)
  return line


def _finish(fig, ax, title, xlabel, ylabel, save_path, ncol=2):
  ax.set_title(title)
  ax.set_xlabel(xlabel)
  ax.set_ylabel(ylabel)
  ax.grid(True, linestyle="--", alpha=0.4)
  ax.legend(loc="best", fontsize=9, ncol=ncol)
  fig.tight_layout()
  fig.savefig(save_path, dpi=200)
  plt.close(fig)
  print(f"Đã lưu: {save_path}")


# ----------------------------------------------------------------------------
# Các đồ thị
# ----------------------------------------------------------------------------
def plot_rewards_by_episode(
    global_rewards: np.ndarray,       # (S, E)
    personal_combined: np.ndarray,    # (S, E, N_SU)
    window: int = 100,
    save_path: str = "plots/reward_convergence.png",
):
  os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
  num_seeds, num_ep = global_rewards.shape
  episodes = np.arange(1, num_ep + 1)
  num_su = personal_combined.shape[2]

  fig, ax = plt.subplots(figsize=(12, 6))
  for i in range(num_su):
    _plot_band(ax, episodes, personal_combined[:, :, i], f"SU {i} personal", window,
               linewidth=1.4, show_raw=True)
  _plot_band(ax, episodes, global_rewards, "Global Reward", window,
             color="black", linestyle="--", linewidth=2.4, show_raw=True)

  suffix = f" - mean ± std của {num_seeds} seed" if num_seeds > 1 else ""
  _finish(fig, ax, f"Reward Convergence per Episode{suffix}", "Episode",
          "Cumulative Episode Reward", save_path)


def plot_losses_by_episode(
    critic_loss: np.ndarray,   # (S, E)
    actor_loss: np.ndarray,    # (S, E, N_SU)
    window: int = 100,
    save_path: str = "plots/loss_convergence.png",
):
  """Vẽ Critic Loss và Actor Loss của từng SU, bỏ qua các episode chưa cập nhật mạng."""
  os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
  start = first_update_episode(critic_loss)
  episodes = np.arange(1, critic_loss.shape[1] + 1)[start:]
  critic_loss = critic_loss[:, start:]
  actor_loss = actor_loss[:, start:, :]
  num_su = actor_loss.shape[2]

  fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

  _plot_band(ax1, episodes, critic_loss, "Critic Loss", window, color="tab:red", show_raw=True)
  ax1.set_title("Critic Loss per Episode")
  ax1.set_ylabel("MSE Loss")
  ax1.grid(True, linestyle="--", alpha=0.4)
  ax1.legend(loc="best", fontsize=9)

  for i in range(num_su):
    _plot_band(ax2, episodes, actor_loss[:, :, i], f"SU {i} Actor Loss", window, show_raw=True)
  ax2.set_title("Actor Loss per Episode (by SU)")
  ax2.set_xlabel("Episode")
  ax2.set_ylabel("Actor Loss")
  ax2.grid(True, linestyle="--", alpha=0.4)
  ax2.legend(loc="best", fontsize=9, ncol=2)

  fig.tight_layout()
  fig.savefig(save_path, dpi=200)
  plt.close(fig)
  print(f"Đã lưu: {save_path}")


def plot_alpha_by_episode(
    alpha: np.ndarray,          # (S, E)
    critic_loss: np.ndarray,    # (S, E) chỉ để xác định episode bắt đầu cập nhật
    window: int = 100,
    save_path: str = "plots/alpha_by_episode.png",
):
  os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
  start = first_update_episode(critic_loss)
  episodes = np.arange(1, alpha.shape[1] + 1)[start:]
  fig, ax = plt.subplots(figsize=(12, 5))
  _plot_band(ax, episodes, alpha[:, start:], "Alpha", window, color="tab:purple", show_raw=True)
  _finish(fig, ax, "Entropy temperature (alpha) per Episode", "Episode", "alpha", save_path, ncol=1)


def plot_su_metric_by_episode(
    metric: np.ndarray,         # (S, E, N_SU)
    metric_name: str,
    y_label: str,
    window: int = 100,
    save_path: str = "plots/metric.png",
):
  """Dùng chung cho data_rate và rho theo từng SU qua từng episode."""
  os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
  episodes = np.arange(1, metric.shape[1] + 1)
  num_su = metric.shape[2]

  fig, ax = plt.subplots(figsize=(12, 6))
  for i in range(num_su):
    _plot_band(ax, episodes, metric[:, :, i], f"SU {i} {metric_name}", window, show_raw=True)
  _finish(fig, ax, f"{metric_name} per Episode (by SU)", "Episode", y_label, save_path)


# ----------------------------------------------------------------------------
# Tóm tắt hội tụ (in ra màn hình)
# ----------------------------------------------------------------------------
def print_convergence_summary(global_rewards: np.ndarray, last: int = 500, tail: int = 200):
  """Với mỗi seed: (1) trung bình ± std của `tail` episode cuối,
  (2) độ dốc hồi quy tuyến tính của `last` episode cuối (reward / 100 episode) kèm ± 2 sai số chuẩn.
  Nếu |slope| < 2*SE thì xu hướng tăng/giảm chưa khác 0 có ý nghĩa -> coi là đã đi ngang (plateau).
  Lưu ý: reward các episode liền kề có tương quan nên SE này hơi lạc quan, chỉ là ước lượng thô."""
  num_seeds, num_ep = global_rewards.shape
  last = min(last, num_ep)
  tail = min(tail, num_ep)
  x = np.arange(last, dtype=np.float64)
  sxx = np.sum((x - x.mean()) ** 2)

  print(f"\n=== TÓM TẮT HỘI TỤ (global reward; {last} episode cuối cho độ dốc, {tail} episode cuối cho mean) ===")
  tail_means = []
  for s in range(num_seeds):
    y = global_rewards[s, -last:]
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    se = np.sqrt(np.sum(resid ** 2) / max(1, last - 2) / sxx)
    t_mean = global_rewards[s, -tail:].mean()
    t_std = global_rewards[s, -tail:].std()
    tail_means.append(t_mean)
    verdict = "đi ngang (plateau)" if abs(slope) < 2 * se else ("còn tăng" if slope > 0 else "đang giảm")
    print(f"  seed {s}: mean={t_mean:7.2f} ± {t_std:5.2f} | slope={slope * 100:+6.2f} ± {2 * se * 100:5.2f} /100 ep -> {verdict}")
  if num_seeds > 1:
    tail_means = np.array(tail_means)
    print(f"  Giữa các seed: mean của mean = {tail_means.mean():.2f}, std = {tail_means.std():.2f}")


# ----------------------------------------------------------------------------
if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Plot MASAC training metrics (1 hoặc nhiều seed)")
  parser.add_argument(
      "--npz",
      type=str,
      nargs="+",
      default=["saved_models/final/training_history.npz"],
      help="Một hoặc nhiều file lịch sử huấn luyện (.npz). Nhiều file = nhiều seed, "
           "ví dụ: --npz saved_models/final_seed*/training_history.npz",
  )
  parser.add_argument("--window", type=int, default=100, help="Cửa sổ moving average")
  parser.add_argument("--out-dir", type=str, default="plots")
  args = parser.parse_args()

  runs = load_runs(args.npz)
  print(f"Đã đọc {len(runs)} file: {args.npz}")

  global_reward = stack_key(runs, "global_reward")
  personal_combined = stack_key(runs, "personal_combined")
  critic_loss = stack_key(runs, "critic_loss")
  actor_loss = stack_key(runs, "actor_loss")

  if global_reward is not None and personal_combined is not None:
    plot_rewards_by_episode(
        global_reward,
        personal_combined,
        window=args.window,
        save_path=os.path.join(args.out_dir, "reward_convergence.png"),
    )
    print_convergence_summary(global_reward)

  if critic_loss is not None and actor_loss is not None:
    plot_losses_by_episode(
        critic_loss,
        actor_loss,
        window=args.window,
        save_path=os.path.join(args.out_dir, "loss_convergence.png"),
    )

    alpha = stack_key(runs, "alpha")
    if alpha is not None:
      plot_alpha_by_episode(
          alpha,
          critic_loss,
          window=args.window,
          save_path=os.path.join(args.out_dir, "alpha_by_episode.png"),
      )

  data_rate = stack_key(runs, "data_rate")
  if data_rate is not None:
    plot_su_metric_by_episode(
        data_rate,
        metric_name="Data Rate",
        y_label="Avg Data Rate per Episode",
        window=args.window,
        save_path=os.path.join(args.out_dir, "data_rate_by_episode.png"),
    )

  rho = stack_key(runs, "rho")
  if rho is not None:
    plot_su_metric_by_episode(
        rho,
        metric_name="Rho (rho)",
        y_label="Avg Rho per Episode",
        window=args.window,
        save_path=os.path.join(args.out_dir, "rho_by_episode.png"),
    )