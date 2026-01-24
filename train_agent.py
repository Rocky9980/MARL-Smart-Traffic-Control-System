import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
import os
from SumoTrafficEnv import SumoTrafficEnv

# Create directories for logs and models
models_dir = "models"
log_dir = "logs"

if not os.path.exists(models_dir):
    os.makedirs(models_dir)

if not os.path.exists(log_dir):
    os.makedirs(log_dir)

# 1. Initialize the environment
env = SumoTrafficEnv(sumo_cfg_file="banashankari.sumocfg", use_gui=False)

# 2. Wrap it for monitoring
env = Monitor(env, log_dir)
env = DummyVecEnv([lambda: env])

# 3. Define the Model
# n_steps=1024 ensures the model updates frequently enough given our longer action duration
model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=log_dir, n_steps=1000, batch_size=50)

# 4. Train the Model
TIMESTEPS = 10000
iters = 0

print("------------------------------------------")
print("🚀 Starting Training (Warnings Suppressed)...")
print("------------------------------------------")

while iters < 100:
    iters += 1
    
    # progress_bar=True helps visualize training speed
    model.learn(total_timesteps=TIMESTEPS, reset_num_timesteps=False, progress_bar=True)
    
    model.save(f"{models_dir}/{TIMESTEPS * iters}")
    print(f"✅ Saved model at step {TIMESTEPS * iters}")

print("Training Complete!")
env.close()