import gymnasium as gym
import numpy as np
import time

# --- PHASE 1: TRAINING (Fast & Blind) ---
# We use render_mode=None so it runs instantly (no window pops up)
env = gym.make('FrozenLake-v1', map_name="4x4", is_slippery=False, render_mode=None)

state_space = env.observation_space.n
action_space = env.action_space.n
q_table = np.zeros((state_space, action_space))

# SETTINGS
total_episodes = 2000        # Give it plenty of tries!
learning_rate = 0.8
discount_factor = 0.95
epsilon = 1.0               # Start with 100% Randomness (Explore)
max_epsilon = 1.0
min_epsilon = 0.01          # Final randomness (Exploit)
decay_rate = 0.005          # Reduce randomness over time

print("🚀 TRAINING STARTED... (Please wait)")

for episode in range(total_episodes):
    state, info = env.reset()
    terminated = False
    truncated = False
    
    while not terminated and not truncated:
        # A. Random vs Greedy
        if np.random.uniform(0, 1) < epsilon:
            action = env.action_space.sample() # Random
        else:
            action = np.argmax(q_table[state, :]) # Smart

        # B. Move
        new_state, reward, terminated, truncated, info = env.step(action)

        # C. Update Q-Table
        q_table[state, action] = q_table[state, action] + learning_rate * (
            reward + discount_factor * np.max(q_table[new_state, :]) - q_table[state, action]
        )

        state = new_state

    # D. Reduce Randomness (Decay Epsilon)
    # As it learns, we want it to use the table more and guess less
    epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)

print("✅ TRAINING FINISHED!")
print("\nLook! The Q-Table now has numbers (The Brain):")
print(np.round(q_table, 3)) # Rounding makes it easier to read
env.close()

# --- PHASE 2: TESTING (Slow & Visual) ---
print("\n🎥 DEMO MODE: Watching the Smart Agent play...")
time.sleep(2)

# Re-create environment with 'human' render mode to watch
env = gym.make('FrozenLake-v1', map_name="4x4", is_slippery=False, render_mode="human")
state, info = env.reset()
terminated = False
truncated = False

while not terminated and not truncated:
    # Always take the BEST action (Exploit only)
    action = np.argmax(q_table[state, :]) 
    
    new_state, reward, terminated, truncated, info = env.step(action)
    state = new_state
    
    time.sleep(0.5) # Slow down so we can see

if reward == 1:
    print("🏆 SUCCESS! The agent learned the path!")
else:
    print("☠️ FAIL! It needs more training.")

env.close()