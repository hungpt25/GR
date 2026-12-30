import os
import sys
import math
import json
import random
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from envs.crn_env import CognitiveRadioEnv
from utils.buffer import MultiAgentReplayBuffer
from models.actor import Actor
from models.critic import CentralizedCritic

# --- 0. CHẠY: python train.py SEED NUM_SU   ví dụ: python train.py 0 10 ---
seed = int(sys.argv[1]) if len(sys.argv) > 1 else None
if seed is not None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# --- 1. KHỞI TẠO MÔI TRƯỜNG VÀ THAM SỐ ---
num_su = int(sys.argv[2]) if len(sys.argv) > 2 else 5
project = os.environ.get("PROJECT", "1") == "1"
penalty = float(os.environ.get("PENALTY", 0.1))
out_dir = f"saved_models/su{num_su}_seed{seed}"
state_dim = 10   # [MỤC 3] 8 đặc trưng cũ + pha PU v[t] + thời gian t/(N-1)
action_dim = 3
# [MỤC 7] Critic dùng TỔNG log_prob của cả num_su agent -> target entropy cũng phải là tổng
target_entropy = -action_dim * num_su
env = CognitiveRadioEnv(num_su=num_su, state_dim=state_dim, project=project, penalty=penalty)
action_low = [0.0, 0.0, 0.0]
action_high = [1.0, env.P_max, 1.0]
global_state_dim = num_su * state_dim
total_action_dim = num_su * action_dim

# Khởi tạo Buffer và Mạng nơ-ron
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('using device:', device)
replay_buffer = MultiAgentReplayBuffer(buffer_size=100000)
actors = [Actor(state_dim, action_dim, action_low=action_low, action_high=action_high).to(device) for _ in range(num_su)]
actor_optimizers = [optim.Adam(actor.parameters(), lr=3e-4) for actor in actors]

critic = CentralizedCritic(global_state_dim=global_state_dim, total_action_dim=total_action_dim).to(device)
target_critic = CentralizedCritic(global_state_dim=global_state_dim, total_action_dim=total_action_dim).to(device)
target_critic.load_state_dict(critic.state_dict())
critic_optimizers = optim.Adam(critic.parameters(), lr=3e-4)
log_alpha = torch.tensor([math.log(0.2)], requires_grad=True, device=device)
alpha_optimizer = torch.optim.Adam([log_alpha], lr=3e-4)

batch_size = 64
update_every = int(os.environ.get("UPDATE_EVERY", 1))  # >1: cập nhật thưa hơn, train nhanh hơn
num_episodes = int(os.environ.get("NUM_EPISODES", 1600))  # có thể ghi đè bằng biến môi trường (dùng cho smoke test)
gamma = 0.99 #Hệ số chiết khấu phần thưởng
tau = 0.005 #Used for soft update

history_personal_combined = []
history_global_reward = []
history_critic_loss = []
history_actor_loss = []  # shape: (num_episodes, num_su)
history_data_rate = []  # shape: (num_episodes, num_su)
history_rho = []  # shape: (num_episodes, num_su)
history_alpha = []


def binarize_k(a):
    """[MỤC 8] a: [B, action_dim] (đã scale về [low, high]).
    Forward: k được nhị phân hóa y như env thực thi (k > 0.5).
    Backward: straight-through, gradient chảy qua k liên tục của actor.
    Nhờ vậy critic luôn nhìn thấy đúng hành động đã thực thi (k ∈ {0, 1})."""
    k = a[:, 0:1]
    k_hard = (k > 0.5).float()
    k_st = k_hard + k - k.detach()
    return torch.cat([k_st, a[:, 1:]], dim=-1)


# --- 2. VÒNG LẶP HUẤN LUYỆN CHÍNH ---
for episode in range(num_episodes):
    states = env.reset()  # [num_su, state_dim], mỗi SU đã có v[t] và t/(N-1) trong quan sát
    episode_reward = 0.0

    ep_personal_sum = np.zeros(num_su, dtype=np.float32)

    ep_critic_loss_sum = 0.0
    ep_actor_loss_sum = np.zeros(num_su, dtype=np.float32)
    ep_alpha_sum = 0.0
    num_updates = 0

    ep_data_rate_sum = np.zeros(num_su, dtype=np.float32)
    ep_rho_sum = np.zeros(num_su, dtype=np.float32)
    num_steps = 0

    done = False
    time_step = 0

    while not done:
        #1. Các actor chọn hành động
        joint_actions = []
        for i, actor in enumerate(actors):
            state_t = torch.as_tensor(states[i], dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                act, _ = actor.sample(state_t)
            a = act.cpu().numpy()[0]
            a[0] = 1.0 if a[0] > 0.5 else 0.0   # [MỤC 8] lưu vào buffer đúng k nhị phân mà env sẽ thực thi
            joint_actions.append(a)

        #2. Thực thi hành động xuống môi trường
        next_states, combined_reward, global_reward, done = env.step(actions=joint_actions, time_step=time_step)

        episode_reward += float(global_reward)
        ep_personal_sum += np.asarray(combined_reward, dtype=np.float32)
        t = time_step
        ep_data_rate_sum += np.asarray(env.data_rate[t], dtype=np.float32)
        ep_rho_sum += np.asarray(env.rho[t], dtype=np.float32)
        num_steps += 1

        # [MỤC 3] local_states và global_states giờ trùng nhau (không còn hàng phụ chứa v)
        # [MỤC 4] done=True chỉ ở bước cuối t = N-1; vì t nằm trong state nên đây là kết thúc thật (không bootstrap)
        replay_buffer.add(global_states=states.copy(),
                          local_states=states.copy(),
                          joint_actions=np.array(joint_actions),
                          personal_rewards=np.array(combined_reward).copy(),
                          next_local_states=next_states.copy(),
                          next_global_states=next_states.copy(),
                          done=done)

        states = next_states

        if replay_buffer.size() >= 600 and (episode * env.N + time_step) % update_every == 0:
            (b_global_states,
             b_local_states,
             b_joint_actions,
             b_personal_rewards,
             b_next_local_states,
             b_next_global_states,
             b_done) = replay_buffer.sample(batch_size=batch_size)

            # b_*_states: [B, num_su, state_dim]
            b_global_states = torch.as_tensor(b_global_states, dtype=torch.float32, device=device).flatten(start_dim=1)
            b_local_states = torch.as_tensor(b_local_states, dtype=torch.float32, device=device)
            b_joint_actions = torch.as_tensor(b_joint_actions, dtype=torch.float32, device=device).flatten(start_dim=1)
            b_next_local_states = torch.as_tensor(b_next_local_states, dtype=torch.float32, device=device)
            b_next_global_states = torch.as_tensor(b_next_global_states, dtype=torch.float32, device=device).flatten(start_dim=1)
            b_personal_rewards = torch.as_tensor(b_personal_rewards, dtype=torch.float32, device=device)
            b_done = torch.as_tensor(b_done, dtype=torch.float32, device=device)

            alpha = log_alpha.exp().detach()
            ep_alpha_sum += float(alpha.item())

            # --- 1. CẬP NHẬT CENTRALIZED CRITIC ---
            critic_optimizers.zero_grad()

            with torch.no_grad():
                next_actions = []
                next_log_probs = []
                for i, actor in enumerate(actors):
                    act, log_prob = actor.sample(b_next_local_states[:, i, :])
                    next_actions.append(binarize_k(act))   # [MỤC 8] k nhị phân giống lúc thực thi
                    next_log_probs.append(log_prob)

                b_next_joint_actions = torch.cat(next_actions, dim=-1)  # [B, total_action_dim]
                sum_next_log_prob = sum(next_log_probs)                 # Tổng entropy của các agent

                target_q1, target_q2 = target_critic(b_next_global_states, b_next_joint_actions)
                min_target_q = torch.min(target_q1, target_q2)

                target_q = min_target_q - alpha * sum_next_log_prob

                batch_total_rewards = b_personal_rewards.sum(dim=-1, keepdim=True)
                expected_q = batch_total_rewards + gamma * (1 - b_done.unsqueeze(1)) * target_q

            current_q1, current_q2 = critic(b_global_states, b_joint_actions)
            critic_loss = F.mse_loss(current_q1, expected_q) + F.mse_loss(current_q2, expected_q)
            ep_critic_loss_sum += float(critic_loss.item())

            critic_loss.backward()
            critic_optimizers.step()

            # --- 2. CẬP NHẬT CÁC MẠNG ACTOR ---
            batch_log_probs = []   # [MỤC 7] gom log_prob của MỖI agent để cập nhật alpha
            with torch.no_grad():   # lấy mẫu hành động của các agent khác 1 lần, nhanh hơn O(N^2)
                others = [binarize_k(act_net.sample(b_local_states[:, j, :])[0]) for j, act_net in enumerate(actors)]
            for i, (actor, actor_optimizer) in enumerate(zip(actors, actor_optimizers)):
                actor_optimizer.zero_grad()

                act, own_log_prob = actor.sample(b_local_states[:, i, :])
                curr_actions = list(others)
                curr_actions[i] = binarize_k(act)   # [MỤC 8] straight-through cho k
                b_curr_joint_actions = torch.cat(curr_actions, dim=-1)

                q1, q2 = critic(b_global_states, b_curr_joint_actions)
                min_q = torch.min(q1, q2)

                actor_loss = (alpha * own_log_prob - min_q).mean()
                ep_actor_loss_sum[i] += float(actor_loss.item())

                actor_loss.backward()
                actor_optimizer.step()
                batch_log_probs.append(own_log_prob.detach())

            #Soft update for target critic
            for target_param, param in zip(target_critic.parameters(), critic.parameters()):
                target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)

            # --- 3. CẬP NHẬT ALPHA ---
            # [MỤC 7] Dùng TỔNG log_prob của cả num_su agent, khớp với entropy trong target của critic
            sum_log_prob = torch.stack(batch_log_probs, dim=0).sum(dim=0)   # [B, 1]
            alpha_loss = -(log_alpha * (sum_log_prob + target_entropy).detach()).mean()

            alpha_optimizer.zero_grad()
            alpha_loss.backward()
            alpha_optimizer.step()
            num_updates += 1

        time_step += 1

    history_global_reward.append(episode_reward)
    history_personal_combined.append(ep_personal_sum)

    denom_upd = max(1, num_updates)
    history_critic_loss.append(ep_critic_loss_sum / denom_upd)
    history_actor_loss.append(ep_actor_loss_sum / denom_upd)
    history_alpha.append(ep_alpha_sum / denom_upd)

    denom_step = max(1, num_steps)
    history_data_rate.append(ep_data_rate_sum / denom_step)
    history_rho.append(ep_rho_sum / denom_step)

    print(
      f"Episode {episode + 1}/{num_episodes} | Total Reward:"
      f" {episode_reward:.2f} | Critic Loss:"
      f" {history_critic_loss[-1]:.4f} | Alpha:"
      f" {history_alpha[-1]:.4f}"
    )


# Tạo thư mục chứa model nếu chưa có
os.makedirs(out_dir, exist_ok=True)
with open(f"{out_dir}/config.json", "w") as fp:
    json.dump({"num_su": num_su, "project": project, "penalty": penalty}, fp)

# 1. Lưu trọng số của tất cả các Actors (vì mỗi SU có một actor riêng)
for i, actor in enumerate(actors):
    torch.save(actor.state_dict(), f"{out_dir}/actor_su_{i}.pth")

# 2. Lưu trọng số của Centralized Critic
torch.save(critic.state_dict(), f"{out_dir}/centralized_critic.pth")

np.savez(
    f"{out_dir}/training_history.npz",
    global_reward=np.array(history_global_reward, dtype=np.float32),
    personal_combined=np.array(history_personal_combined, dtype=np.float32),
    critic_loss=np.array(history_critic_loss, dtype=np.float32),
    actor_loss=np.array(history_actor_loss, dtype=np.float32),
    data_rate=np.array(history_data_rate, dtype=np.float32),
    rho=np.array(history_rho, dtype=np.float32),
    alpha=np.array(history_alpha, dtype=np.float32),
)
print("Saved to", out_dir)