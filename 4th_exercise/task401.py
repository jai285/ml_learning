import random
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
import gymnasium as gym

class Qnetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class Replaybuffer:
    def __init__(self,capacity: int):
        self.buffer=deque(maxlen=capacity)
    def push(self,state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    def sample(self,batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
                    torch.tensor(np.array(states), dtype=torch.float32),
                    torch.tensor(actions, dtype=torch.int64),
                    torch.tensor(rewards, dtype=torch.float32),
                    torch.tensor(np.array(next_states), dtype=torch.float32),
                    torch.tensor(dones, dtype=torch.float32),
                )
    def __len__(self):
        return len(self.buffer)


class DQL:
    def __init__(
        self,
        env,
        gamma: float = 0.99,
        lr: float = 1e-3,
        batch_size: int = 64,
        buffer_capacity: int = 10_000,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        target_update_freq: int = 100,
    ):
        self.env = env
        self.state_dim = env.observation_space.shape[0]
        self.action_dim = env.action_space.n

        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.step_count = 0

        self.buffer = Replaybuffer(capacity=buffer_capacity)

        self.online_net = Qnetwork(self.state_dim, self.action_dim)
        self.target_net = Qnetwork(self.state_dim, self.action_dim)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=lr)

    def select_action(self, state) -> int:
        if random.random() < self.epsilon:
            return self.env.action_space.sample()

        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            q_values = self.online_net(state_t)
            return int(q_values.argmax(dim=1).item())

    def train_step(self):
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        q_values = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(dim=1)[0]
            targets = rewards + self.gamma * max_next_q * (1.0 - dones)

        loss = F.smooth_l1_loss(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return loss.item()

    def fit(self, num_episodes: int = 500, solve_threshold: float = 475.0):
        episode_rewards = []
        rolling_avgs = []

        for ep in range(1, num_episodes + 1):
            state, _ = self.env.reset()
            total_reward = 0.0
            done = False

            while not done:
                action = self.select_action(state)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                self.buffer.push(state, action, reward, next_state, float(terminated))
                self.train_step()

                state = next_state
                total_reward += reward

            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            episode_rewards.append(total_reward)

            avg_100 = float(np.mean(episode_rewards[-100:]))
            rolling_avgs.append(avg_100)

            if ep % 25 == 0:
                print(
                    f"Episode {ep:3d} | Reward: {total_reward:5.1f} | "
                    f"100-Ep Avg: {avg_100:6.2f} | Epsilon: {self.epsilon:.3f}"
                )

            if len(episode_rewards) >= 100 and avg_100 >= solve_threshold:
                print(f"Solved CartPole-v1 in {ep} episodes! (100-Ep Avg: {avg_100:.2f})")
                break

        return episode_rewards, rolling_avgs

if __name__ == "__main__":
    env = gym.make("CartPole-v1")
    agent = DQL(
        env,
        lr=5e-4,
        epsilon_decay=0.985,
        target_update_freq=500,
    )
    rewards, rolling_avgs = agent.fit(num_episodes=500)
    env.close()

    plt.figure(figsize=(10, 5))
    plt.plot(rewards, alpha=0.35, label="Episode Reward")
    plt.plot(rolling_avgs, lw=2, label="100-Episode Rolling Avg")
    plt.axhline(475, color="green", linestyle="--", label="Solved Threshold (475)")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("PyTorch DQN on CartPole-v1")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
