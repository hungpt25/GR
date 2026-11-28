import random
from collections import deque
import numpy as np

class MultiAgentReplayBuffer:
    def __init__(self, buffer_size):
        self.buffer_size = buffer_size
        self.buffers = deque(maxlen=buffer_size)

    def add(self, global_states, local_states, joint_actions, personal_rewards, next_local_states, next_global_states, done):
        self.buffers.append((global_states, local_states, joint_actions, personal_rewards, next_local_states, next_global_states, done))

    def sample(self, batch_size):
        buffer = self.buffers 
        samples = random.sample(buffer, batch_size)
        global_states, local_states, joint_actions, personal_rewards, next_local_states, next_global_states, done = zip(*samples)
        
        return (np.array(global_states), 
                np.array(local_states), 
                np.array(joint_actions), 
                np.array(personal_rewards), 
                np.array(next_local_states), 
                np.array(next_global_states),
                np.array(done))

    def size(self):
        return len(self.buffers)