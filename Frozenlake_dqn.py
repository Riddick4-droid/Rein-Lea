import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import matplotlib.pyplot as plt

class DQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64,128)
        self.fc3 = nn.Linear(128, output_size)
    def forward(self,x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return torch.relu(self.fc3(x))

#agent dictionary
class ReplayMemory:
    def __init__(self, capacity=10000):
        self.memory = deque(maxlen=capacity)
    def push(self, state, action, reward, next_state, done):
        self.memory.append(( state, action, reward, next_state, done))
    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
    def __len__(self):
        return len(self.memory)
    
env = gym.make('FrozenLake-v1', is_slippery=False, render_mode='human')


#dynamic input size detector
#check if the observation space is Box (continuous) or discrete (integer)

if hasattr(env.observation_space, "shape") and env.observation_space.shape:
    input_size = env.observation_space.shape[0]
    is_discrete = False
else:
    input_size = env.observation_space.n
    is_discrete = True

output_size = env.action_space.n

print(f"Observation Space: {env.observation_space}")
print(f"Input size (to network): {input_size}")
print(f"Action Space (output size): {output_size}")


def process_state(state):
    """Convert raw state into a tensor the network understands"""
    if is_discrete:
        # One-Hot encode: e.g., state=5 -> [0,0,0,0,0,1,0,...]
        one_hot = torch.eye(input_size)[state]
        return one_hot.float().unsqueeze(0)  # Add batch dimension
    else:
        # Continuous: just convert to float tensor
        return torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    
#hyperparameters
learning_rate = 0.0001
discount_factor = 0.99
epsilon = 1.0
epsilon_decay = 0.995
min_epsilon = 0.01
batch_size = 64
num_episodes = 2000  # FrozenLake might need more episodes
target_update_frequency = 10


#initializing networks
policy_net = DQN(input_size, output_size)
target_net = DQN(input_size, output_size)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=learning_rate)
memory = ReplayMemory(capacity=10000)

episode_rewards = []

#training loop

print("\nStarting Training...")

train_env = gym.make('FrozenLake-v1', is_slippery=False, render_mode='human')

for episode in range(num_episodes):
    state, _ = train_env.reset()
    state = process_state(state)  #convert raw state into a tensor for nn
    total_reward = 0
    done = False

    while not done:
        # Act
        if random.random() < epsilon:
            action = train_env.action_space.sample() #explore
        else:
            with torch.no_grad():
                q_values = policy_net(state)
                action = torch.argmax(q_values).item() #exploit the most successful path

        # Take action
        next_state, reward, terminated, truncated, _ = train_env.step(action)
        done = terminated or truncated
        total_reward += reward
        next_state = process_state(next_state)

        # Store memory
        memory.push(state, action, reward, next_state, done)
        state = next_state

        # Learn from memory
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
        print(f"Episode {episode+1}: Steps={total_reward}, Avg={avg_reward:.2f}, Epsilon={epsilon:.3f}")

train_env.close()

print("Training Complete!")


print("\nTesting...")

test_env = gym.make(env.spec.id, render_mode='human', is_slippery=False)

n_test_epi = 10

for episode in range(n_test_epi):
    state, _ = test_env.reset()
    state = process_state(state)
    total_reward = 0
    done = False
    
    while not done:
        with torch.no_grad(): #do not update weights during testing
            q_values = policy_net(state) #take the states and predict actions(qvalues)
            action = torch.argmax(q_values).item()
        
        state, reward, terminated, truncated, _ = test_env.step(action)
        done = terminated or truncated
        total_reward += reward
        state = process_state(state)
    
    print(f"Test {episode+1}: {total_reward} steps")

test_env.close()

#plot
plt.plot(episode_rewards)
plt.title('DQN Training')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.grid(True)
plt.show()