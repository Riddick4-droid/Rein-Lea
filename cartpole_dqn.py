import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import defaultdict, deque
import matplotlib.pyplot as plt
import numpy as np
import gymnasium as gym


#the neural net

class DQN(nn.Module):
    def __init__(self, input_size=4, output_size=2):
        super(DQN, self).__init__()
        # A simple 3-layer brain
        self.fc1 = nn.Linear(input_size, 128)  # Layer 1: 4 inputs -> 128 neurons
        self.fc2 = nn.Linear(128, 128)         # Layer 2: 128 -> 128 neurons
        self.fc3 = nn.Linear(128, output_size) # Layer 3: 128 -> 2 outputs (Left/Right Q-values)

    def forward(self,x):
        # Pass data through layers with ReLU activation (non-linearity)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)  # Output raw Q-values



#REPLAY MEMORY (The agent's "diary")
class ReplayMemory:
    def __init__(self, capacity=10000):
        self.memory = deque(maxlen=capacity)  # Auto-deletes oldest memories
    
    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
    
    def __len__(self):
        return len(self.memory)


env = gym.make('CartPole-v1', render_mode="human")

input_size = 4          # Cart position, velocity, angle, angular velocity
output_size = 2         # Left, Right

learning_rate = 0.001
discount_factor = 0.99
epsilon = 1.0
epsilon_decay = 0.995
min_epsilon = 0.01
batch_size = 64
num_episodes = 1000
target_update_frequency = 10  # How often to sync the target network

# 4. INITIALIZE NETWORKS & OPTIMIZER
policy_net = DQN(input_size, output_size)   # The main brain that learns
target_net = DQN(input_size, output_size)   # The stable brain for calculating targets
target_net.load_state_dict(policy_net.state_dict())  # Make them identical at start
target_net.eval()  # Target network never trains, just predicts

optimizer = optim.Adam(policy_net.parameters(), lr=learning_rate)
memory = ReplayMemory(capacity=10000)

episode_rewards = []

# TRAINING LOOP
print("Starting DQN Training on CPU...")

train_env = gym.make("CartPole-v1" ,render_mode="human")
for episode in range(num_episodes):
    state, _ = train_env.reset()
    state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)  # Convert to tensor
    total_reward = 0
    done = False

    while not done:
        # ACT: Epsilon-Greedy (Identical to Q-Table!)
        if random.random() < epsilon:
            action = train_env.action_space.sample()  # Explore
        else:
            with torch.no_grad():
                q_values = policy_net(state)    # Get Q-values from Neural Network
                action = torch.argmax(q_values).item()  # Exploit

        # TAKE ACTION 
        next_state, reward, terminated, truncated, _ = train_env.step(action)
        done = terminated or truncated
        total_reward += reward
        
        # Convert next_state to tensor
        next_state_tensor = torch.tensor(next_state, dtype=torch.float32).unsqueeze(0)
        
        # STORE MEMORY (New!)
        memory.push(state, action, reward, next_state_tensor, done)
        
        # Move to next state
        state = next_state_tensor

        # LEARN: Sample from memory (New!) 
        if len(memory) >= batch_size:
            # Grab random batch from memory
            batch = memory.sample(batch_size)
            
            # Unpack batch
            states = torch.cat([s for s, a, r, ns, d in batch])
            actions = torch.tensor([a for s, a, r, ns, d in batch], dtype=torch.long).unsqueeze(1)
            rewards = torch.tensor([r for s, a, r, ns, d in batch], dtype=torch.float32).unsqueeze(1)
            next_states = torch.cat([ns for s, a, r, ns, d in batch])
            dones = torch.tensor([d for s, a, r, ns, d in batch], dtype=torch.float32).unsqueeze(1)

            # Calculate Current Q-values (from policy_net)
            current_q_values = policy_net(states).gather(1, actions)

            # Calculate Target Q-values (using target_net for stability)
            with torch.no_grad():
                max_next_q = target_net(next_states).max(1, keepdim=True)[0]
                target_q_values = rewards + (discount_factor * max_next_q * (1 - dones))

            # Calculate Loss (Mean Squared Error between prediction and reality)
            loss = nn.MSELoss()(current_q_values, target_q_values)

            # Backpropagation (Update Neural Network weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # EPISODE COMPLETE 
    episode_rewards.append(total_reward)
    epsilon = max(min_epsilon, epsilon * epsilon_decay)

    # Sync target network every X episodes
    if episode % target_update_frequency == 0:
        target_net.load_state_dict(policy_net.state_dict())

    if (episode + 1) % 10 == 0:
        avg_reward = np.mean(episode_rewards[-10:])
        print(f"Episode {episode+1}: Steps={total_reward}, Avg={avg_reward:.1f}, Epsilon={epsilon:.3f}")

print("Training Complete!")


# TEST (WITH RENDER)
print("\nTesting the DQN Agent...")

test_env = gym.make('CartPole-v1', render_mode='human')

test_episodes = 100

for episode in range(test_episodes):
    state, _ = test_env.reset()
    state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    total_reward = 0
    done = False
    
    while not done:
        with torch.no_grad():
            q_values = policy_net(state)
            action = torch.argmax(q_values).item()
        
        state, reward, terminated, truncated, _ = test_env.step(action)
        done = terminated or truncated
        total_reward += reward
        state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    
    print(f"Test {episode+1}: {total_reward} steps")

test_env.close()


# PLOT
plt.plot(episode_rewards)
plt.title('DQN CartPole Training')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.grid(True)
plt.show()
