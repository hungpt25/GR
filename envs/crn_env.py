import numpy as np

class CognitiveRadioEnv:
    OBS_DIM = 10  # 8 đặc trưng cũ + pha PU (v[t]) + thời gian chuẩn hóa (t/(N-1))
    ACTION_DIM = 2  # hành động của mỗi SU: [u, rho]
    SAFETY = 0.999  # chừa biên làm tròn cho ràng buộc năng lượng và nhiễu PU

    def __init__(self, num_su, state_dim=10):
        assert state_dim == self.OBS_DIM, f"state_dim phải bằng {self.OBS_DIM}"
        self.N_SU = num_su                      #Số lượng SU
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
        self.w1 = 0.5                           #Phạt năng lượng
        self.w2 = 0.5                           #Phạt nhiễu
        self.beta = 0.5                         #Hệ số cân bằng giữa phần thưởng cá nhân và phần thưởng toàn cục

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
        self.rho = np.zeros((self.N, self.N_SU))   #Tỉ lệ thời gian thu năng lượng của SU
        self.u = np.zeros((self.N, self.N_SU))     #Mức dùng công suất an toàn (agent chọn), u in [0, 1]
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
        self.u[:] = 0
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


    def calculate_penalties(self, time_step, SU_index):
        return (self.w1 * max(0, self.energy_used[time_step][SU_index] - self.C[time_step][SU_index]) +
                self.w2 * max(0, self.noise_to_PU[time_step][SU_index] - (self.I_pr1 if time_step < self.A else self.I_pr2)))  #Tính toán phạt năng lượng và phạt nhiễu


    def step(self, actions, time_step): #actions[i] = [u_i_t, rho_i_t]
        t = time_step
        self.current_step = t

        # ---- Vòng 1: đổi hành động [u, rho] của TẤT CẢ SU thành P_st (ràng buộc thỏa theo cấu trúc) ----
        # Công suất hiệu dụng Pe = (1 - rho) * P_st = u * Pe_max, với
        # Pe_max = SAFETY * min(C, I_pr / g_st_pr, (1 - rho) * P_max)  -> luôn thỏa ràng buộc năng lượng và nhiễu PU
        I_pr = self.I_pr1 if t < self.A else self.I_pr2
        for i in range(self.N_SU):
            u = float(np.clip(actions[i][0], 0.0, 1.0))
            rho = float(np.clip(actions[i][1], 0.0, 1.0))
            g_pr = self.g_st_pr1[t][i] if t < self.A else self.g_st_pr2[t][i]
            pe_max = self.SAFETY * min(self.C[t][i], I_pr / max(g_pr, 1e-9), (1.0 - rho) * self.P_max)
            pe = u * pe_max
            self.u[t][i] = u
            self.rho[t][i] = rho
            self.k[t][i] = 0.0   # k cố định bằng 0: vừa thu năng lượng vừa truyền; im lặng = (u = 0)
            self.P_st[t][i] = pe / (1.0 - rho) if (1.0 - rho) > 1e-6 else 0.0
        self.P_pt[t] = self.powers[t]  #Công suất phát của PU

        # ---- Vòng 2: tính năng lượng, nhiễu, SINR, reward (lúc này action của mọi SU đã là của step t) ----
        step_global_reward = 0.0
        for i in range(self.N_SU):
            #Năng lượng thu hoạch của SU
            self.E[t][i] = self.calculate_energy_harvested(t, i)
            #Năng lượng sử dụng của SU
            self.energy_used[t][i] = (1 - self.k[t][i]) * self.P_st[t][i] * self.T * (1 - self.rho[t][i])

            #Năng lượng dự trữ ở đầu khe t+1 = min(C_max, C[t] + E[t] - energy_used[t])
            if t < self.N - 1:
                self.C[t + 1][i] = min(self.C_max, self.C[t][i] + self.E[t][i] - self.energy_used[t][i])

            #Nhiễu từ các SU khác (dùng action của step hiện tại, không còn giá trị cũ)
            self.SU_noise[t][i] = sum(
                (1 - self.rho[t][j]) * self.P_st[t][j] * self.g_st_sr[t][j][i]
                for j in range(self.N_SU) if j != i
            )

            #Signal to Noise plus Interference Ratio (SINR) của SU
            SINR_1 = ((1 - self.rho[t][i]) * self.P_st[t][i] * self.g_st_sr[t][i][i]) / (self.N_0 + self.P_pt[t][0] * self.g_pt1_sr[t][i] + self.SU_noise[t][i])
            SINR_2 = ((1 - self.rho[t][i]) * self.P_st[t][i] * self.g_st_sr[t][i][i]) / (self.N_0 + self.SU_noise[t][i])

            if t < self.A: #PU1 đang hoạt động
                self.data_rate[t][i] = self.T * np.log2(1 + SINR_1)
                self.noise_to_PU[t][i] = (1 - self.rho[t][i]) * self.P_st[t][i] * self.g_st_pr1[t][i]
            else: #PU2 đang hoạt động
                self.data_rate[t][i] = self.T * np.log2(1 + SINR_2)
                self.noise_to_PU[t][i] = (1 - self.rho[t][i]) * self.P_st[t][i] * self.g_st_pr2[t][i]

            #Thưởng cá nhân không phạt của SU
            I_pr = self.I_pr1 if t < self.A else self.I_pr2
            if self.k[t][i] == 0 and (1 - self.rho[t][i]) * self.P_st[t][i] * self.T <= self.C[t][i] and self.noise_to_PU[t][i] <= I_pr:
                self.personal_reward[t][i] = self.data_rate[t][i]
            elif self.k[t][i] == 1 and (1 - self.rho[t][i]) * self.P_st[t][i] * self.T > self.C[t][i]:
                self.personal_reward[t][i] = 0
            else:
                self.personal_reward[t][i] = -1

            step_global_reward += self.personal_reward[t][i] #Thưởng toàn cục
            self.penalties[t][i] = self.calculate_penalties(t, i)

        self.global_reward = step_global_reward

        #Tính toán phần thưởng cá nhân (đã trộn với toàn cục) của SU
        for i in range(self.N_SU):
            self.personal_reward_combined[t][i] = self.beta * self.global_reward + (1 - self.beta) * (self.personal_reward[t][i] - self.penalties[t][i])

        #Cập nhật trạng thái của SU ở đầu khe thời gian tiếp theo (t+1)
        if t < self.N - 1:
            for su_index in range(self.N_SU):
                self.get_local_observation(t + 1, su_index)

        # ---- [MỤC 4] Chạy đủ N bước (t = 0..N-1); bước cuối là kết thúc thật của bài toán hữu hạn ----
        # self.S[N] luôn bằng 0 và sẽ bị mask bởi (1 - done) khi tính target Q.
        done = (t == self.N - 1)

        # .copy() để replay buffer không giữ view của mảng nội bộ
        return self.S[t + 1].copy(), self.personal_reward_combined[t].copy(), self.global_reward, done