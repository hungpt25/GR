import numpy as np

class CognitiveRadioEnv:
    OBS_DIM = 10  # 8 đặc trưng cũ + pha PU (v[t]) + thời gian chuẩn hóa (t/(N-1))

    def __init__(self, num_su, state_dim=10, project=True, penalty=0.1):
        assert state_dim == self.OBS_DIM, f"state_dim phải bằng {self.OBS_DIM}"
        self.N_SU = num_su                      #Số lượng SU
        self.project = project                  #True: actions[i][1] là TỈ LỆ của công suất khả thi (không thể vi phạm)
        self.penalty = penalty                  #Phạt khi phát gây nhiễu PU quá ngưỡng (chỉ dùng khi project=False)
        self.P_max = 1                          #Công suất phát tối đa
        self.N = 20                             #Số lượng kênh (số khe thời gian trong một episode)
        self.A = 10                             #Số kênh bị chiếm bởi PU1
        self.I_pr1 = 0.5                        #Ngưỡng chịu nhiễu
        self.I_pr2 = 0.5
        self.eta = 0.9                          #Hiệu suất thu hoạch năng lượng
        self.T = 1                              #Thời gian trong một khe thời gian
        self.N_0 = 1                            #Nhiễu Gauss
        self.E_max = 0.2                        #Năng lượng tối đa thu thập
        self.C_max = 0.5                        #Năng lượng dự trữ tối đa
        self.epsilon = 1.0                      #Hệ số kênh truyền

        # (N + 1) hàng: hàng cuối (index N) luôn bằng 0, dùng làm next_state của bước cuối (đã bị mask bởi done)
        # Không còn hàng phụ chứa v ở cuối nữa: v đã nằm trong quan sát của từng SU.
        self.S = np.zeros((self.N + 1, self.N_SU, state_dim))

        self.data_rate = np.zeros((self.N, self.N_SU))
        self.personal_reward_combined = np.zeros((self.N, self.N_SU))
        self.personal_reward = np.zeros((self.N, self.N_SU))
        self.global_reward = 0
        self.penalties = np.zeros((self.N, self.N_SU))

        self.P_st = np.zeros((self.N, self.N_SU))  #Công suất phát của SU_tx
        self.P_pt = np.zeros((self.N, 2))  #Công suất phát của PU
        self.k = np.zeros((self.N, self.N_SU))    #Chỉ số hành động SU (0: thu năng lượng + truyền tin, 1: thu năng lượng)
        self.rho = np.zeros((self.N, self.N_SU))   #Hệ số kênh truyền của SU
        self.E_ambient = np.random.uniform(0, self.E_max, size=self.N)  #Năng lượng thu hoạch từ môi trường
        self.energy_used = np.zeros((self.N, self.N_SU))  #Năng lượng sử dụng của SU
        self.noise_to_PU = np.zeros((self.N, self.N_SU))  #Nhiễu gây ra cho PU bởi SU
        self.SU_noise = np.zeros((self.N, self.N_SU))
        self.powers = []


    def generate_random_channel(self):
        self.powers = []
        self.g_pt1_st = np.random.exponential(scale=1 / self.epsilon, size=(self.N, self.N_SU))  #Khởi tạo kênh truyền từ PU1 đến SU_tx
        self.g_pt2_st = np.random.exponential(scale=1 / self.epsilon, size=(self.N, self.N_SU))  #Khởi tạo kênh truyền từ PU2 đến SU_tx
        self.g_pt1_sr = np.random.exponential(scale=1 / self.epsilon, size=(self.N, self.N_SU))  #Khởi tạo kênh truyền từ PU1 đến SU_rx
        self.g_pt1_pr1 = np.random.exponential(scale=1 / self.epsilon, size=(self.N))  #Khởi tạo kênh truyền từ PU1 đến PU1
        self.g_pt2_pr2 = np.random.exponential(scale=1 / self.epsilon, size=(self.N))  #Khởi tạo kênh truyền từ PU2 đến PU2
        self.g_st_pr1 = np.random.exponential(scale=1 / self.epsilon, size=(self.N, self.N_SU))  #Khởi tạo kênh truyền từ SU_tx đến PU1
        self.g_st_pr2 = np.random.exponential(scale=1 / self.epsilon, size=(self.N, self.N_SU))  #Khởi tạo kênh truyền từ SU_tx đến PU2
        self.g_st_sr = np.random.exponential(scale=1 / self.epsilon, size=(self.N, self.N_SU, self.N_SU))  #Khởi tạo kênh truyền từ SU_tx đến SU_rx
        self.E_ambient = np.random.uniform(0, self.E_max, size=self.N)
        for i in range(self.N):
            PU_Power1 = np.random.uniform(0, self.P_max)
            PU_Power2 = np.random.uniform(0, self.P_max)
            self.powers.append([PU_Power1, PU_Power2])


    def get_local_observation(self, time_step, su_index):
        self.S[time_step][su_index] = np.array((
            self.E[time_step - 1][su_index] if time_step > 0 else 0,
            self.C[time_step][su_index],
            self.g_pt1_st[time_step][su_index],
            self.g_pt2_st[time_step][su_index],
            self.g_st_sr[time_step][su_index][su_index],
            self.g_pt1_sr[time_step][su_index],
            self.g_st_pr1[time_step][su_index],
            self.g_st_pr2[time_step][su_index],
            self.v[time_step],                      # [MỤC 3] pha PU: 1 = PU1 hoạt động, 0 = PU2
            time_step / (self.N - 1),               # [MỤC 3] thời gian chuẩn hóa về [0, 1]
        ))
        return self.S[time_step][su_index]


    def reset(self):
        self.global_reward = 0.0
        self.E = np.zeros((self.N, self.N_SU))  #Khởi tạo năng lượng thu hoạch ban đầu
        self.C = np.zeros((self.N, self.N_SU))  #Khởi tạo năng lượng dự trữ ban đầu
        self.SU_noise = np.zeros((self.N, self.N_SU))
        self.P_st[:] = 0
        self.k[:] = 0
        self.rho[:] = 0
        self.generate_random_channel()
        self.v = [1] * self.A + [0] * (self.N - self.A)  #A khe đầu bị chiếm bởi PU1, các khe còn lại bởi PU2
        self.S[:] = 0
        for su_index in range(self.N_SU):
            self.get_local_observation(0, su_index)
        return self.S[0].copy()


    def calculate_energy_harvested(self, time_step, SU_index):
        return (self.rho[time_step][SU_index] *
                self.T *
                (self.P_pt[time_step][0] + self.P_pt[time_step][1]) *
                self.eta *
                (self.g_pt1_st[time_step][SU_index] + self.g_pt2_st[time_step][SU_index]) +
                self.E_ambient[time_step])


    def step(self, actions, time_step): #action: [k, P (hoặc tỉ lệ công suất nếu project), rho]
        t = time_step
        I_pr = self.I_pr1 if t < self.A else self.I_pr2
        g_pr = self.g_st_pr1[t] if t < self.A else self.g_st_pr2[t]
        self.P_pt[t] = self.powers[t]

        # Vòng 1: xác định công suất THỰC SỰ phát của mọi SU
        for i in range(self.N_SU):
            k = 1.0 if actions[i][0] > 0.5 else 0.0   # 0: thu năng lượng + truyền tin, 1: chỉ thu năng lượng
            rho = float(actions[i][2])
            if self.project:
                # x = (1-rho)*P, chặn bởi pin, ngưỡng nhiễu PU và P_max
                x_max = max(0.0, min(self.C[t][i], I_pr / (g_pr[i] + 1e-12), (1 - rho) * self.P_max))
                x = float(actions[i][1]) / self.P_max * x_max
            else:
                x = (1 - rho) * float(actions[i][1])
                if x > self.C[t][i]:    # không đủ năng lượng thì không phát được
                    x = 0.0
            if k == 1.0:                # chỉ thu năng lượng: không phát, không gây nhiễu
                x = 0.0
            self.k[t][i] = k
            self.rho[t][i] = rho
            self.P_st[t][i] = x / (1 - rho) if rho < 1 else 0.0

        # Vòng 2: năng lượng, nhiễu, SINR, reward
        tx = (1 - self.rho[t]) * self.P_st[t]
        for i in range(self.N_SU):
            self.E[t][i] = self.calculate_energy_harvested(t, i)
            self.energy_used[t][i] = tx[i] * self.T
            if t < self.N - 1:
                self.C[t + 1][i] = min(self.C_max, self.C[t][i] + self.E[t][i] - self.energy_used[t][i])
            self.SU_noise[t][i] = float(np.dot(tx, self.g_st_sr[t][:, i]) - tx[i] * self.g_st_sr[t][i][i])
            pu = self.P_pt[t][0] * self.g_pt1_sr[t][i] if t < self.A else 0.0
            sinr = tx[i] * self.g_st_sr[t][i][i] / (self.N_0 + pu + self.SU_noise[t][i])
            self.noise_to_PU[t][i] = tx[i] * g_pr[i]
            violated = self.noise_to_PU[t][i] > I_pr + 1e-9
            rate = self.T * np.log2(1 + sinr)
            self.data_rate[t][i] = 0.0 if violated else rate     # chỉ đếm throughput HỢP LỆ
            self.personal_reward[t][i] = -self.penalty if violated else rate

        self.global_reward = float(self.personal_reward[t].sum())
        # Critic cộng reward của các agent lại, nên mỗi agent nhận phần của riêng nó (không cần beta)
        self.personal_reward_combined[t] = self.personal_reward[t]

        if t < self.N - 1:
            for su_index in range(self.N_SU):
                self.get_local_observation(t + 1, su_index)
        done = (t == self.N - 1)
        return self.S[t + 1].copy(), self.personal_reward_combined[t].copy(), self.global_reward, done
