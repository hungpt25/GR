import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from envs.crn_env import CognitiveRadioEnv
from utils.buffer import MultiAgentReplayBuffer
from models.actor import Actor
from models.critic import CentralizedCritic
import os

# --- 1. KHỞI TẠO MÔI TRƯỜNG VÀ THAM SỐ ---
num_su = 5
state_dim = 8  
action_dim = 3
alpha = 0.2  # Hệ số nhiệt độ entropy
target_entropy = -action_dim
env = CognitiveRadioEnv(num_su=num_su, state_dim=state_dim)
action_low = [0.0, 0.0, 0.0]
action_high = [1.0, env.P_max, 1.0]
global_state_dim = num_su * state_dim
total_action_dim = num_su * action_dim

# Khởi tạo Buffer và Mạng nơ-ron
replay_buffer = MultiAgentReplayBuffer(buffer_size=100000)
actors = [Actor(state_dim, action_dim, action_low=action_low, action_high=action_high) for _ in range(num_su)]
actor_optimizers = [optim.Adam(actor.parameters(), lr=3e-4) for actor in actors]

critic = CentralizedCritic(global_state_dim=global_state_dim, total_action_dim=total_action_dim)
target_critic = CentralizedCritic(global_state_dim=global_state_dim, total_action_dim=total_action_dim)
target_critic.load_state_dict(critic.state_dict())
critic_optimizers = optim.Adam(critic.parameters(), lr=3e-4)
log_alpha = torch.zeros(1, requires_grad=True)
alpha_optimizer = torch.optim.Adam([log_alpha], lr=3e-4)

batch_size = 64
num_episodes = 1600
gamma = 0.99 #Hệ số chiết khấu phần thưởng
tau = 0.005 #Used for soft update

powers = []
for i in range(env.N):   
    PU_Power = np.random.uniform(0, env.P_max)
    powers.append(PU_Power)

def get_global_state(local_states):
    return np.concatenate(local_states)

# --- 2. VÒNG LẶP HUẤN LUYỆN CHÍNH ---
for episode in range(num_episodes):
    global_states = env.reset()
    episode_reward = 0
    done = False
    time_step = 0
    local_states = global_states[:-1]
    while not done:
        #1. Các actor chọn hành động
        joint_actions = []
        for i, actor in enumerate(actors):
            act, _ = actor.sample(torch.FloatTensor(local_states[i]).unsqueeze(0))
            joint_actions.append(act.detach().cpu().numpy()[0])

        #2. Thực thi hành động xuống môi trường
        next_global_states, combined_reward, global_reward, done = env.step(actions=joint_actions, time_step=time_step, PU_power=powers[time_step])
        next_local_states = next_global_states[:-1]

        replay_buffer.add(global_states=global_states, 
                        local_states=local_states,
                        joint_actions=joint_actions, 
                        personal_rewards=combined_reward,
                        next_local_states=next_local_states,
                        next_global_states=next_global_states, done=done)

        episode_reward += global_reward
        local_states = next_local_states
        global_states = next_global_states

        if(replay_buffer.size() >= 1000):
            (b_global_states, 
             b_local_states, 
             b_joint_actions, 
             b_personal_rewards, 
             b_next_local_states, 
             b_next_global_states,
             b_done) = replay_buffer.sample(batch_size=batch_size)

            b_global_states = torch.as_tensor(b_global_states[:, :-1, :], dtype=torch.float32).flatten(start_dim=1)
            b_local_states = torch.as_tensor(b_local_states, dtype=torch.float32)
            b_joint_actions = torch.as_tensor(b_joint_actions, dtype=torch.float32).flatten(start_dim=1)
            b_next_local_states = torch.as_tensor(b_next_local_states, dtype=torch.float32)
            b_next_global_states = torch.as_tensor(b_next_global_states[:, :-1, :], dtype=torch.float32).flatten(start_dim=1)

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

                alpha = log_alpha.exp()
                
                # Tính giá trị mục tiêu y (Bao gồm cả phần thưởng lai tổng cộng và thành phần Entropy)
                target_q = min_target_q - alpha * sum_next_log_prob
                
                # Tổng hợp phần thưởng của tất cả các agent trong batch làm phần thưởng toàn cục
                # b_rewards có dạng [batch_size, num_su], ta sum theo chiều ngang (dim=-1)
                batch_total_rewards = torch.FloatTensor(b_personal_rewards).sum(dim=-1, keepdim=True)
                
                expected_q = batch_total_rewards + gamma * (1 - torch.FloatTensor(b_done).unsqueeze(1)) * target_q

            # Tính Q hiện tại từ mạng Critic chính
            current_q1, current_q2 = critic(b_global_states, b_joint_actions)

            # Tính MSE Loss cho cả 2 mạng Q1 và Q2
            critic_loss = F.mse_loss(current_q1, expected_q) + F.mse_loss(current_q2, expected_q)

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
                        act, log_prob = act_net.sample(torch.FloatTensor(b_local_states[:, j, :]))
                        curr_actions.append(act)
                        curr_log_probs.append(log_prob)
                    else:
                        # Các agent khác coi như đóng băng gradient tạm thời khi tối ưu agent i (hoặc cho phép tất cả cùng học)
                        with torch.no_grad():
                            act, _ = act_net.sample(torch.FloatTensor(b_local_states[:, j, :]))
                            curr_actions.append(act)
                            
                # Ghép lại thành joint_actions mới nhất
                b_curr_joint_actions = torch.cat(curr_actions, dim=-1)
                
                # Đưa vào mạng Critic chính để đánh giá
                q1, q2 = critic(torch.FloatTensor(b_global_states), b_curr_joint_actions)
                min_q = torch.min(q1, q2)
                
                # Hàm loss của Actor: Tối đa hóa Q-value đồng thời tối đa hóa Entropy (cộng alpha * log_prob)
                actor_loss = (alpha * curr_log_probs[0] - min_q).mean()
                
                # Lan truyền ngược và cập nhật trọng số Actor
                actor_loss.backward()
                actor_optimizer.step()

            #Soft update for target critic
            if episode % 5 == 0 and episode != 0:
                for target_param, param in zip(target_critic.parameters(), critic.parameters()):
                    target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)

            
            
            alpha_loss = -(log_alpha * (log_prob + target_entropy).detach()).mean() # type: ignore

            alpha_optimizer.zero_grad()
            alpha_loss.backward()
            alpha_optimizer.step()
            
        time_step += 1

    print(f"Episode {episode + 1}/{num_episodes} | Total Reward: {episode_reward:.2f}")


# Tạo thư mục chứa model nếu chưa có
os.makedirs("saved_models/final", exist_ok=True)

# 1. Lưu trọng số của tất cả các Actors (vì mỗi SU có một actor riêng)
for i, actor in enumerate(actors):
    torch.save(actor.state_dict(), f"saved_models/final/actor_su_{i}.pth")

# 2. Lưu trọng số của Centralized Critic
torch.save(critic.state_dict(), "saved_models/final/centralized_critic.pth")

print("Saved")