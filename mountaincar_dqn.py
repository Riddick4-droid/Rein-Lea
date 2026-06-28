import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings(action="ignore")

#ENVIRONMENT WRAPPER (The "Reward Shaper")
class RewardShapingWrapper(gym.Wrapper):
    """Adds a progress bonus to guide the car to the right."""
    def __init__(self, env):
        super().__init__(env)
        self.last_position = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_position = obs[0]  # obs[0] is the car's x-position
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Extract current position
        current_position = obs[0]
        
        # Calculate progress (how much we moved right)
        progress = current_position - self.last_position
        
        # SHAPED REWARD:
        # -1 for living (standard)
        # + progress * 10 (bonus for moving right, penalty for moving left)
        shaped_reward = -1.0 + (progress * 10.0)
        
        # If we actually reach the goal, give a massive bonus
        if terminated and current_position >= 0.5:  # Goal is at 0.5
            shaped_reward = 100.0
        
        self.last_position = current_position
        return obs, shaped_reward, terminated, truncated, info


# DQN NETWORK (Identical to CartPole)
class DQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, output_size)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


# REPLAY MEMORY

class ReplayMemory:
    def __init__(self, capacity=10000):
        self.memory = deque(maxlen=capacity)
    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
    def __len__(self):
        return len(self.memory)


# ENVIRONMENT SETUP
base_env = gym.make('MountainCar-v0', render_mode="human")
env = RewardShapingWrapper(base_env)  

input_size = env.observation_space.shape[0]  # 2 (Position, Velocity)
output_size = env.action_space.n              # 3 (Left, Neutral, Right)


# HYPERPARAMETERS 
learning_rate = 0.001
discount_factor = 0.99
epsilon = 1.0
epsilon_decay = 0.997   # Decay slower so it explores longer
min_epsilon = 0.01
batch_size = 64
num_episodes = 1000
target_update_frequency = 10


# INITIALIZE NETWORKS
policy_net = DQN(input_size, output_size)
target_net = DQN(input_size, output_size)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=learning_rate)
memory = ReplayMemory(capacity=10000)

episode_rewards = []

# TRAINING LOOP
print("Starting MountainCar DQN with Reward Shaping...")
print("Episode | Steps | Max Pos | Avg Reward (Last 50)")

for episode in range(num_episodes):
    state, _ = env.reset()
    state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    total_reward = 0
    done = False
    max_position = -1.2  # Track how far right it got

    while not done:
        # Epsilon-Greedy
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                q_values = policy_net(state)
                action = torch.argmax(q_values).item()

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward
        max_position = max(max_position, next_state[0])

        next_state_tensor = torch.tensor(next_state, dtype=torch.float32).unsqueeze(0)
        memory.push(state, action, reward, next_state_tensor, done)
        state = next_state_tensor

        # Learn
        if len(memory) >= batch_size:
            batch = memory.sample(batch_size)
            states = torch.cat([s for s, a, r, ns, d in batch])
            actions = torch.tensor([a for s, a, r, ns, d in batch], dtype=torch.long).unsqueeze(1)
            rewards = torch.tensor([r for s, a, r, ns, d in batch], dtype=torch.float32).unsqueeze(1)
            next_states = torch.cat([ns for s, a, r, ns, d in batch])
            dones = torch.tensor([d for s, a, r, ns, d in batch], dtype=torch.float32).unsqueeze(1)

            current_q = policy_net(states).gather(1, actions)
            with torch.no_grad():
                max_next_q = target_net(next_states).max(1, keepdim=True)[0]
                target_q = rewards + (discount_factor * max_next_q * (1 - dones))

            loss = nn.MSELoss()(current_q, target_q)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    episode_rewards.append(total_reward)
    epsilon = max(min_epsilon, epsilon * epsilon_decay)

    if episode % target_update_frequency == 0:
        target_net.load_state_dict(policy_net.state_dict())

    if (episode + 1) % 50 == 0:
        avg_reward = np.mean(episode_rewards[-50:])
        print(f"{episode+1:7d} | {len(episode_rewards):5d} | {max_position:7.3f} | {avg_reward:12.2f}")

print("Training Complete!")


# 8. TEST (WITH RENDER)
print("\nTesting the trained agent..!")

# Create a fresh environment WITHOUT the wrapper for testing (so we see raw reward)
# But we need the wrapper to navigate? Actually, we want to see the raw performance.
# We'll use the wrapped one for testing because the agent learned on the shaped rewards.
# However, for a fair test, we keep the wrapper but that's fine.
test_env = RewardShapingWrapper(gym.make('MountainCar-v0', render_mode='human'))

for episode in range(3):
    state, _ = test_env.reset()
    state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    total_reward = 0
    done = False
    steps = 0
    
    while not done and steps < 1000:
        with torch.no_grad():
            q_values = policy_net(state)
            action = torch.argmax(q_values).item()
        
        state, reward, terminated, truncated, _ = test_env.step(action)
        done = terminated or truncated
        total_reward += reward
        state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        steps += 1
    
    print(f"Test {episode+1}: Steps={steps}, Reached Goal={steps < 200}")

test_env.close()

# PLOT
plt.plot(episode_rewards)
plt.title('MountainCar DQN with Reward Shaping')
plt.xlabel('Episode')
plt.ylabel('Shaped Reward')
plt.grid(True)
plt.show()