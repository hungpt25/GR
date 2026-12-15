import argparse
import os
import matplotlib.pyplot as plt
import numpy as np


def moving_average(data: np.ndarray, window: int = 30) -> np.ndarray:
  if len(data) < window:
    return data
  kernel = np.ones(window, dtype=np.float32) / window
  return np.convolve(data, kernel, mode="valid")


def plot_rewards_by_episode(
    global_rewards: np.ndarray,
    personal_combined: np.ndarray,
    window: int = 30,
    save_path: str = "plots/reward_convergence.png",
):
  """
    global_rewards: shape (num_episodes,)
    personal_combined: shape (num_episodes, num_su)
    """
  out_dir = os.path.dirname(save_path)
  if out_dir:
    os.makedirs(out_dir, exist_ok=True)

  episodes = np.arange(1, len(global_rewards) + 1)
  num_su = personal_combined.shape[1]

  plt.figure(figsize=(12, 6))

  for i in range(num_su):
    su_series = personal_combined[:, i]
    plt.plot(episodes, su_series, alpha=0.18, linewidth=0.9)
    if len(su_series) >= window:
      ma_su = moving_average(su_series, window)
      plt.plot(
          episodes[window - 1 :],
          ma_su,
          linewidth=1.8,
          label=f"SU {i} personal_combined (MA-{window})",
      )
    else:
      plt.plot(episodes, su_series, linewidth=1.8, label=f"SU {i} personal_combined")

  plt.plot(episodes, global_rewards, color="black", alpha=0.2, linewidth=1.0)
  if len(global_rewards) >= window:
    ma_global = moving_average(global_rewards, window)
    plt.plot(
        episodes[window - 1 :],
        ma_global,
        color="black",
        linewidth=2.5,
        linestyle="--",
        label=f"Global Reward (MA-{window})",
    )
  else:
    plt.plot(
        episodes,
        global_rewards,
        color="black",
        linewidth=2.5,
        linestyle="--",
        label="Global Reward",
    )

  plt.title("Reward Convergence per Episode (Personal Combined vs. Global)")
  plt.xlabel("Episode")
  plt.ylabel("Cumulative Episode Reward")
  plt.grid(True, linestyle="--", alpha=0.4)
  plt.legend(loc="best", fontsize=9, ncol=2)
  plt.tight_layout()
  plt.savefig(save_path, dpi=200)
  plt.close()
  print(f"Đã lưu biểu đồ hội tụ tại: {save_path}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Plot episode reward convergence")
  parser.add_argument(
      "--npz",
      type=str,
      default="saved_models/final/reward_history.npz",
      help="Đường dẫn tới file reward_history.npz",
  )
  parser.add_argument(
      "--window",
      type=int,
      default=30,
      help="Độ dài cửa sổ moving average",
  )
  parser.add_argument(
      "--out",
      type=str,
      default="plots/reward_convergence.png",
      help="Đường dẫn file ảnh đầu ra",
  )
  args = parser.parse_args()

  data = np.load(args.npz)
  global_rewards = data["global_reward"]
  personal_combined = data["personal_combined"]

  plot_rewards_by_episode(
      global_rewards=global_rewards,
      personal_combined=personal_combined,
      window=args.window,
      save_path=args.out,
  )