import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import time

#creating the environment
#this is like a simulation with objects that help the agent learn and interact
env = gym.make("CartPole-v1", render_mode="rgb_array")

#discretizing the state space
#cartpole has continuous states (position, velocity, angle, angular velocity)
#q-learning needs discrete states so we need to bin them into buckets

def discretize_state(state, bins):
    """convert continuous state into discrete state index"""
    discrete_state = []

    for i in range(len(state)):
        #where state = [cart_position, cart_velocity, pole_angle, pole_angular_velocity]

        #clip state to avoid going out of bounds
        clipped = np.clip(state[i], env.observation_space.low[i], env.observation_space.high[i])
        #find which bin it belongs to
        bin_index = np.digitize(clipped, bins[i]) -1
        discrete_state.append(bin_index)
    return tuple(discrete_state)


#define bins for each of the 4 state variables
#we use fewer bins  to keep the Q-table small and learning faster
num_bins = 20

bins = [
    np.linspace(-2.4,2.4,num_bins), #cart position (-2.4 to 2.4)
    np.linspace(-3.0,3.0,num_bins), #cart velocity (-3.0 to 3.0)
    np.linspace(-0.5,0.5,num_bins), #pole angle (-0.5 to 0.5 rad)
    np.linspace(-3.0,3.0,num_bins)  #pole angular velocity (-3.0 to 3.0)
]

#initializing the q-table
#q-table: [state][action] -> estimated future reward
#using defaultdict so any unseen state defaults to all zeros

q_table = defaultdict(lambda: np.zeros(env.action_space.n))


#hyperparameters
learning_rate = 0.1          # How much to update Q-values (alpha)
discount_factor = 0.95       # How much to value future rewards (gamma)
epsilon = 1.0                # Exploration rate (starts at 100% random)
epsilon_decay = 0.995        # How much to reduce epsilon each episode
min_epsilon = 0.01           # Never explore less than 1%
num_episodes = 2000          # Number of games to play
max_steps = 500              # Max steps per episode (CartPole ends at 500)


#training loop
print("Starting training...")
print("Episode | Steps | Reward | Epsilon")
print("-----------------------------------")

# Create the environment with render_mode='human' for training
train_env = gym.make('CartPole-v1', render_mode='human')


#store rewards for plotting
episode_rewards = []
episode_lengths = []

for episode in range(num_episodes):
    #reset environment
    state, _ = train_env.reset()
    discrete_state = discretize_state(state, bins)
    total_reward = 0

    for step in range(max_steps):
        #act: choose action (epsilon-greedy)
        if np.random.random() < epsilon:
            action = train_env.action_space.sample()
        else:
            #exploit: best known action
            action = np.argmax(q_table[discrete_state])
        
        #take action
        next_state, reward, terminated, truncated, _ = train_env.step(action)
        done = terminated or truncated
        total_reward += reward

        #discretize next state
        next_discrete_state = discretize_state(next_state, bins)

        #learn: update q_table
        #q_learning rule update:
        #Q(s,a)  = Q(s,a) +lr * [reward + gamma * max_a' Q(s',a') - Q(s,a)]
        current_q = q_table[discrete_state][action]
        max_next_q = np.max(q_table[next_discrete_state]) if not done else 0
        new_q = current_q + learning_rate * (reward + discount_factor * max_next_q - current_q)
        q_table[discrete_state][action] = new_q

        #move to next state
        discrete_state = next_discrete_state

        #stop if done
        if done:
            break

    #epsilon complete
    episode_rewards.append(total_reward)
    episode_lengths.append(step + 1)

    #decay exploration rate
    epsilon = max(min_epsilon, epsilon * epsilon_decay)

    #print progress every 50 episodes
    if (episode + 1) % 50 == 0:
        avg_reward = np.mean(episode_rewards[-50:])
        print(f"{episode+1:7d} | {step+1:5d} | {total_reward:6.0f} | {epsilon:7.3f} | Avg: {avg_reward:.1f}")

print("training complete")
train_env.close()  # Close window when training ends

#test the trained agent
print("\n Testing the trained agent...")
test_env = gym.make("CartPole-v1", render_mode="human")

#reset epsilon to  0 (no exploration during testing)
test_epsilon = 0.0
num_test_episodes = 100
test_rewards = []

for episode in range(num_test_episodes):
    state,_ = test_env.reset()
    discrete_state = discretize_state(state, bins)
    total_reward = 0
    done = False

    while not done:
        #always choose best action (no exploration)
        action = np.argmax(q_table[discrete_state])
        state, reward, terminated, truncated, _ = test_env.step(action)
        done = terminated or truncated
        total_reward += reward
        discrete_state = discretize_state(state, bins)


    test_rewards.append(total_reward)
    print(f"test {episode+1}: {total_reward} steps")
    
test_env.close()
print(f"Average test reward: {np.mean(test_rewards):.1f}")
print(f"maximum possible: 500")


#plotting the test results
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(episode_rewards)
plt.title('Total Reward per Episode')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(episode_lengths)
plt.title('Steps per Episode')
plt.xlabel('Episode')
plt.ylabel('Steps')
plt.grid(True)

plt.tight_layout()
plt.show()

#close the env


print("\nDone!")

