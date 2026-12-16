import argparse
import os
import matplotlib.pyplot as plt
import numpy as np


def moving_average(data: np.ndarray, window: int = 30) -> np.ndarray:
  if len(data) < window:
    return data
  kernel = np.ones(window, dtype=np.float32) / window
  return np.convolve(data, kernel, mode="valid")


def _plot_series_with_ma(
    ax,
    episodes: np.ndarray,
    series: np.ndarray,
    label: str,
    window: int,
    color=None,
    linestyle="-",
    linewidth: float = 1.8,
):
  ax.plot(episodes, series, color=color, alpha=0.18, linewidth=0.9)
  if len(series) >= window:
    ma = moving_average(series, window)
    ax.plot(
        episodes[window - 1 :],
        ma,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        label=f"{label} (MA-{window})",
    )
  else:
    ax.plot(
        episodes,
        series,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        label=label,
    )


def plot_rewards_by_episode(
    global_rewards: np.ndarray,
    personal_combined: np.ndarray,
    window: int = 30,
    save_path: str = "plots/reward_convergence.png",
):
  os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
  episodes = np.arange(1, len(global_rewards) + 1)
  num_su = personal_combined.shape[1]

  fig, ax = plt.subplots(figsize=(12, 6))
  for i in range(num_su):
    _plot_series_with_ma(
        ax, episodes, personal_combined[:, i], f"SU {i} personal", window
    )
  _plot_series_with_ma(
      ax,
      episodes,
      global_rewards,
      "Global Reward",
      window,
      color="black",
      linestyle="--",
      linewidth=2.4,
  )

  ax.set_title("Reward Convergence per Episode")
  ax.set_xlabel("Episode")
  ax.set_ylabel("Cumulative Episode Reward")
  ax.grid(True, linestyle="--", alpha=0.4)
  ax.legend(loc="best", fontsize=9, ncol=2)
  fig.tight_layout()
  fig.savefig(save_path, dpi=200)
  plt.close(fig)
  print(f"Đã lưu: {save_path}")


def plot_losses_by_episode(
    critic_loss: np.ndarray,
    actor_loss: np.ndarray,
    window: int = 30,
    save_path: str = "plots/loss_convergence.png",
):
  """Vẽ Critic Loss và Actor Loss của từng SU (không vẽ alpha_loss)."""
  os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
  episodes = np.arange(1, len(critic_loss) + 1)
  num_su = actor_loss.shape[1]

  fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

  _plot_series_with_ma(
      ax1, episodes, critic_loss, "Critic Loss", window, color="tab:red"
  )
  ax1.set_title("Critic Loss per Episode")
  ax1.set_ylabel("MSE Loss")
  ax1.grid(True, linestyle="--", alpha=0.4)
  ax1.legend(loc="best", fontsize=9)

  for i in range(num_su):
    _plot_series_with_ma(
        ax2, episodes, actor_loss[:, i], f"SU {i} Actor Loss", window
    )
  ax2.set_title("Actor Loss per Episode (by SU)")
  ax2.set_xlabel("Episode")
  ax2.set_ylabel("Actor Loss")
  ax2.grid(True, linestyle="--", alpha=0.4)
  ax2.legend(loc="best", fontsize=9, ncol=2)

  fig.tight_layout()
  fig.savefig(save_path, dpi=200)
  plt.close(fig)
  print(f"Đã lưu: {save_path}")


def plot_su_metric_by_episode(
    metric: np.ndarray,
    metric_name: str,
    y_label: str,
    window: int = 30,
    save_path: str = "plots/metric.png",
):
  """Dùng chung cho data_rate và rho theo từng SU qua từng episode."""
  os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
  episodes = np.arange(1, len(metric) + 1)
  num_su = metric.shape[1]

  fig, ax = plt.subplots(figsize=(12, 6))
  for i in range(num_su):
    _plot_series_with_ma(ax, episodes, metric[:, i], f"SU {i} {metric_name}", window)

  ax.set_title(f"{metric_name} per Episode (by SU)")
  ax.set_xlabel("Episode")
  ax.set_ylabel(y_label)
  ax.grid(True, linestyle="--", alpha=0.4)
  ax.legend(loc="best", fontsize=9, ncol=2)
  fig.tight_layout()
  fig.savefig(save_path, dpi=200)
  plt.close(fig)
  print(f"Đã lưu: {save_path}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Plot MASAC training metrics")
  parser.add_argument(
      "--npz",
      type=str,
      default="saved_models/final/training_history.npz",
      help="Đường dẫn tới file lịch sử huấn luyện (.npz)",
  )
  parser.add_argument("--window", type=int, default=30)
  parser.add_argument("--out-dir", type=str, default="plots")
  args = parser.parse_args()

  data = np.load(args.npz)

  if "global_reward" in data and "personal_combined" in data:
    plot_rewards_by_episode(
        data["global_reward"],
        data["personal_combined"],
        window=args.window,
        save_path=os.path.join(args.out_dir, "reward_convergence.png"),
    )

  if "critic_loss" in data and "actor_loss" in data:
    plot_losses_by_episode(
        data["critic_loss"],
        data["actor_loss"],
        window=args.window,
        save_path=os.path.join(args.out_dir, "loss_convergence.png"),
    )

  if "data_rate" in data:
    plot_su_metric_by_episode(
        data["data_rate"],
        metric_name="Data Rate",
        y_label="Avg Data Rate per Episode",
        window=args.window,
        save_path=os.path.join(args.out_dir, "data_rate_by_episode.png"),
    )

  if "rho" in data:
    plot_su_metric_by_episode(
        data["rho"],
        metric_name="Rho (rho)",
        y_label="Avg Rho per Episode",
        window=args.window,
        save_path=os.path.join(args.out_dir, "rho_by_episode.png"),
    )