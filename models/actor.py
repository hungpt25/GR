import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0

class Actor(nn.Module):
    action_low: torch.Tensor
    action_high: torch.Tensor

    def __init__(self, state_dim, action_dim, action_low, action_high, hidden_dim=128):
        super(Actor, self).__init__()
        #Các lớp ẩn
        self.l1 = nn.Linear(state_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        #Lớp đầu ra mean và log standard deviation
        self.mean_layer = nn.Linear(hidden_dim, action_dim)
        self.std_log_layer = nn.Linear(hidden_dim, action_dim)
        self.register_buffer("action_low", torch.tensor(action_low, dtype=torch.float32))
        self.register_buffer("action_high", torch.tensor(action_high, dtype=torch.float32))

    def forward(self, state):
        a = F.relu(self.l1(state))
        a = F.relu(self.l2(a))

        mean = self.mean_layer(a)
        log_std = self.std_log_layer(a)
 
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, state: torch.Tensor):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        dist = Normal(mean, std)

        u = dist.rsample()  # Reparameterization trick
        action = torch.tanh(u)

        log_prob = dist.log_prob(u) - torch.log(1 - action**2 + 1e-5)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        scale = (self.action_high - self.action_low) / 2
        action = self.action_low + (action + 1) * scale
        return action, log_prob

    def select_action(self, state): #For test
        # Bước 1: Chuẩn bị dữ liệu đầu vào cho PyTorch
        state = torch.FloatTensor(state).unsqueeze(0)

        # Bước 2: Cho state đi qua mạng để lấy giá trị Mean (bỏ qua log_std)
        mean, _ = self.forward(state)

        # Bước 3: Đưa Mean qua hàm Tanh và quy đổi về biên độ thực tế
        action = torch.tanh(mean)
        scale = (self.action_high - self.action_low) / 2
        scaled_action = self.action_low + (action + 1) * scale

        # Bước 4: Chuyển đổi ngược từ Tensor về mảng NumPy để môi trường hiểu được
        return scaled_action.detach().cpu().numpy()[0]