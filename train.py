import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from envs.crn_env import CognitiveRadioEnv
from utils.buffer import MultiAgentReplayBuffer
from models.actor import Actor
from models.critic import CentralizedCritic
import os
import math

# --- 1. KHỞI TẠO MÔI TRƯỜNG VÀ THAM SỐ ---
num_su = 5
state_dim = 8  
action_dim = 3
target_entropy = -action_dim
env = CognitiveRadioEnv(num_su=num_su, state_dim=state_dim)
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
log_alpha = torch.tensor(
    [math.log(0.2)],
    requires_grad=True,
    device=device
)
alpha_optimizer = torch.optim.Adam([log_alpha], lr=3e-4)

batch_size = 64
num_episodes = 1600
gamma = 0.99 #Hệ số chiết khấu phần thưởng
tau = 0.005 #Used for soft update

history_personal_combined = ([])
history_global_reward = []
history_critic_loss = []
history_actor_loss = []  # shape: (num_episodes, num_su)
history_data_rate = []  # shape: (num_episodes, num_su)
history_rho = []  # shape: (num_episodes, num_su)
    
    
def debug_one_episode(env, actors, device="cpu"):
    global_states = env.reset()
    local_states = global_states[:-1]
    done = False
    time_step = 0

    cnt_k0_tx_ok = 0      # k == 0 và thỏa mãn điều kiện thưởng data_rate
    cnt_k1_harv_ok = 0    # k == 1 và thỏa mãn điều kiện nhánh elif hiện tại
    cnt_else_pen = 0      # Rơi vào nhánh else (-1.0)
    cnt_k0 = 0
    cnt_k1 = 0

    all_data_rate = []
    all_noise_pu = []
    all_energy_used = []
    all_C = []
    all_penalties = []
    all_p_reward = []
    all_comb_reward = []

    while not done:
        joint_actions = []
        with torch.no_grad():
            for i, actor in enumerate(actors):
                act, _ = actor.sample(torch.FloatTensor(local_states[i]).unsqueeze(0).to(device))
                joint_actions.append(act.detach().cpu().numpy()[0])

        next_global_states, combined_reward, global_reward, done = env.step(
            actions=joint_actions,
            time_step=time_step
        )
        next_local_states = next_global_states[:-1]

        t = time_step
        for i in range(env.N_SU):
            k_val = env.k[t][i]
            p_st_val = env.P_st[t][i]
            rho_val = env.rho[t][i]
            c_val = env.C[t][i]
            e_used_val = env.energy_used[t][i]
            noise_val = env.noise_to_PU[t][i]
            p_rew_val = env.personal_reward[t][i]
            pen_val = env.penalties[t][i]

            if k_val == 0:
                cnt_k0 += 1
            else:
                cnt_k1 += 1

            # Kiểm tra khớp đúng logic nhánh trong crn_env_4.py
            tx_req = (1 - rho_val) * p_st_val * env.T
            if k_val == 0 and tx_req <= c_val and noise_val <= env.I_pr1:
                cnt_k0_tx_ok += 1
            elif k_val == 1 and tx_req > c_val:
                cnt_k1_harv_ok += 1
            else:
                cnt_else_pen += 1

            all_data_rate.append(env.data_rate[t][i])
            all_noise_pu.append(noise_val)
            all_energy_used.append(e_used_val)
            all_C.append(c_val)
            all_penalties.append(pen_val)
            all_p_reward.append(p_rew_val)

        all_comb_reward.append(np.sum(combined_reward))
        local_states = next_local_states
        global_states = next_global_states
        time_step += 1

    total_su_steps = len(all_p_reward)
    print("\n================ DEBUG 1 EPISODE ================")
    print(f"Tổng số (step x SU) : {total_su_steps} | k=0: {cnt_k0}, k=1: {cnt_k1}")
    print(f"Nhánh k=0 thưởng DR : {cnt_k0_tx_ok}/{total_su_steps} ({cnt_k0_tx_ok/total_su_steps*100:.1f}%)")
    print(f"Nhánh k=1 thưởng 0  : {cnt_k1_harv_ok}/{total_su_steps} ({cnt_k1_harv_ok/total_su_steps*100:.1f}%)")
    print(f"Nhánh else (-1)     : {cnt_else_pen}/{total_su_steps} ({cnt_else_pen/total_su_steps*100:.1f}%)")
    print("-------------------------------------------------")
    print(f"Avg data_rate       : {np.mean(all_data_rate):.4f}")
    print(f"Avg noise_to_PU     : {np.mean(all_noise_pu):.4f} (I_pr1={env.I_pr1}, I_pr2={env.I_pr2})")
    print(f"Avg energy_used     : {np.mean(all_energy_used):.4f}")
    print(f"Avg battery C[t]    : {np.mean(all_C):.4f} (C_max={env.C_max})")
    print(f"Avg penalties       : {np.mean(all_penalties):.4f}")
    print(f"Avg personal_reward : {np.mean(all_p_reward):.4f}")
    print(f"Sum combined_reward : {np.sum(all_comb_reward):.2f}")
    print("=================================================\n")

def get_global_state(local_states):
    return np.concatenate(local_states)

# --- 2. VÒNG LẶP HUẤN LUYỆN CHÍNH ---
for episode in range(num_episodes):
    global_states = env.reset()
    episode_reward = 0.0
    
    ep_personal_sum = np.zeros(num_su, dtype=np.float32)
    
    ep_critic_loss_sum = 0.0
    ep_actor_loss_sum = np.zeros(num_su, dtype=np.float32)
    num_updates = 0
    
    ep_data_rate_sum = np.zeros(num_su, dtype=np.float32)
    ep_rho_sum = np.zeros(num_su, dtype=np.float32)
    num_steps = 0
    
    done = False
    time_step = 0
    local_states = global_states[:-1]
    while not done:
        #1. Các actor chọn hành động
        joint_actions = []
        for i, actor in enumerate(actors):
            state_t = torch.as_tensor(local_states[i], dtype=torch.float32, device=device).unsqueeze(0)
            act, _ = actor.sample(state_t)
            joint_actions.append(act.detach().cpu().numpy()[0])

        #2. Thực thi hành động xuống môi trường
        next_global_states, combined_reward, global_reward, done = env.step(actions=joint_actions, time_step=time_step)
        next_local_states = next_global_states[:-1]
        
        episode_reward += float(global_reward)
        ep_personal_sum += np.asarray(combined_reward, dtype=np.float32)
        t = time_step
        if hasattr(env, "data_rate"):
            ep_data_rate_sum += np.asarray(env.data_rate[t], dtype=np.float32)
        if hasattr(env, "rho"):
            ep_rho_sum += np.asarray(env.rho[t], dtype=np.float32)
        num_steps += 1

        replay_buffer.add(global_states=global_states.copy(), 
                        local_states=local_states.copy(),
                        joint_actions=joint_actions.copy(), 
                        personal_rewards=combined_reward.copy(),
                        next_local_states=next_local_states.copy(),
                        next_global_states=next_global_states.copy(), done=done)

        local_states = next_local_states
        global_states = next_global_states

        if(replay_buffer.size() >= 600):
            (b_global_states, 
             b_local_states, 
             b_joint_actions, 
             b_personal_rewards, 
             b_next_local_states, 
             b_next_global_states,
             b_done) = replay_buffer.sample(batch_size=batch_size)

            b_global_states = torch.as_tensor(b_global_states[:, :-1, :], dtype=torch.float32, device=device).flatten(start_dim=1)
            b_local_states = torch.as_tensor(b_local_states, dtype=torch.float32, device=device)
            b_joint_actions = torch.as_tensor(b_joint_actions, dtype=torch.float32, device=device).flatten(start_dim=1)
            b_next_local_states = torch.as_tensor(b_next_local_states, dtype=torch.float32, device=device)
            b_next_global_states = torch.as_tensor(b_next_global_states[:, :-1, :], dtype=torch.float32, device=device).flatten(start_dim=1)
            b_personal_rewards = torch.as_tensor(b_personal_rewards, dtype=torch.float32, device=device)
            b_done = torch.as_tensor(b_done, dtype=torch.float32, device=device)

            #Loss and param update for actor and critic go here
            # --- 1. CẬP NHẬT CENTRALIZED CRITIC ---
            critic_optimizers.zero_grad()

            with torch.no_grad():
                # Lấy mẫu hành động tiếp theo từ các Actor cho trạng thái tiếp theo (next_states)
                next_actions = []
                next_log_probs = []
                for i, actor in enumerate(actors):
                    # b_next_local_states[i] có dạng [batch_size, state_dim]
                    act, log_prob = actor.sample(b_next_local_states[:, i, :])
                    next_actions.append(act)
                    next_log_probs.append(log_prob)
                
                # Ghép nối hành động tiếp theo của tất cả SU thành joint_actions toàn cục
                b_next_joint_actions = torch.cat(next_actions, dim=-1) # Kích thước: [batch_size, total_action_dim]
                sum_next_log_prob = sum(next_log_probs)                # Tổng entropy của các agent
                
                # Tính Q-target từ mạng Target Critic
                target_q1, target_q2 = target_critic(b_next_global_states, b_next_joint_actions)
                min_target_q = torch.min(target_q1, target_q2)

                alpha_val = log_alpha.exp().detach()
                
                # Tính giá trị mục tiêu y (Bao gồm cả phần thưởng lai tổng cộng và thành phần Entropy)
                target_q = min_target_q - alpha_val * sum_next_log_prob
                
                # Tổng hợp phần thưởng của tất cả các agent trong batch làm phần thưởng toàn cục
                # b_rewards có dạng [batch_size, num_su], ta sum theo chiều ngang (dim=-1)
                batch_total_rewards = b_personal_rewards.sum(dim=-1, keepdim=True)
                
                expected_q = batch_total_rewards + gamma * (1 - b_done.unsqueeze(1)) * target_q

            # Tính Q hiện tại từ mạng Critic chính
            current_q1, current_q2 = critic(b_global_states, b_joint_actions)

            # Tính MSE Loss cho cả 2 mạng Q1 và Q2
            critic_loss = F.mse_loss(current_q1, expected_q) + F.mse_loss(current_q2, expected_q)
            ep_critic_loss_sum += float(critic_loss.item())

            # Lan truyền ngược và cập nhật trọng số Critic
            critic_loss.backward()
            critic_optimizers.step()

            # --- 2. CẬP NHẬT CÁC MẠNG ACTOR ---
            for i, (actor, actor_optimizer) in enumerate(zip(actors, actor_optimizers)):
                actor_optimizer.zero_grad()
                
                # Lấy hành động hiện tại từ chính Actor này thông qua reparameterization trick
                # để giữ luồng gradient chảy qua mạng Critic
                curr_actions = []
                curr_log_probs = []
                
                for j, act_net in enumerate(actors):
                    if j == i:
                        # Agent hiện tại lấy mẫu hành động có giữ gradient
                        act, log_prob = act_net.sample(b_local_states[:, j, :])
                        curr_actions.append(act)
                        curr_log_probs.append(log_prob)
                    else:
                        # Các agent khác coi như đóng băng gradient tạm thời khi tối ưu agent i (hoặc cho phép tất cả cùng học)
                        with torch.no_grad():
                            act, _ = act_net.sample(b_local_states[:, j, :])
                            curr_actions.append(act)
                            
                # Ghép lại thành joint_actions mới nhất
                b_curr_joint_actions = torch.cat(curr_actions, dim=-1)
                
                # Đưa vào mạng Critic chính để đánh giá
                q1, q2 = critic(b_global_states, b_curr_joint_actions)
                min_q = torch.min(q1, q2)
                
                # Hàm loss của Actor: Tối đa hóa Q-value đồng thời tối đa hóa Entropy (cộng alpha * log_prob)
                actor_loss = (alpha_val * curr_log_probs[0] - min_q).mean()
                ep_actor_loss_sum[i] += float(actor_loss.item())
                
                # Lan truyền ngược và cập nhật trọng số Actor
                actor_loss.backward()
                actor_optimizer.step()

            #Soft update for target critic
            for target_param, param in zip(target_critic.parameters(), critic.parameters()):
                target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)

            
            
            alpha_loss = -(log_alpha * (log_prob + target_entropy).detach()).mean() 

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

    denom_step = max(1, num_steps)
    history_data_rate.append(ep_data_rate_sum / denom_step)
    history_rho.append(ep_rho_sum / denom_step)

    print(
      f"Episode {episode + 1}/{num_episodes} | Total Reward:"
      f" {episode_reward:.2f} | Critic Loss:"
      f" {history_critic_loss[-1]:.4f}"
  )
    if (episode + 1) % 200 == 0:
        debug_one_episode(env, actors, device=device)
    


# Tạo thư mục chứa model nếu chưa có
os.makedirs("saved_models/final", exist_ok=True)

# 1. Lưu trọng số của tất cả các Actors (vì mỗi SU có một actor riêng)
for i, actor in enumerate(actors):
    torch.save(actor.state_dict(), f"saved_models/final/actor_su_{i}.pth")

# 2. Lưu trọng số của Centralized Critic
torch.save(critic.state_dict(), "saved_models/final/centralized_critic.pth")

np.savez(
    "saved_models/final/training_history.npz",
    global_reward=np.array(history_global_reward, dtype=np.float32),
    personal_combined=np.array(history_personal_combined, dtype=np.float32),
    critic_loss=np.array(history_critic_loss, dtype=np.float32),
    actor_loss=np.array(history_actor_loss, dtype=np.float32),
    data_rate=np.array(history_data_rate, dtype=np.float32),
    rho=np.array(history_rho, dtype=np.float32),
)
print("Saved")