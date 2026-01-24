import gymnasium as gym
from stable_baselines3 import PPO
import os
import sys

# 1. IMPORT YOUR CUSTOM ENV CLASS
# Make sure SumoTrafficEnv.py is in the same folder as this script
from SumoTrafficEnv import SumoTrafficEnv  

# ==========================================
# 2. CONFIGURATION
# ==========================================
model_path = "models/810000.zip"  # Update if you want a different step
config_file = "banashankari.sumocfg"

# ==========================================
# 3. SETUP ENVIRONMENT (Use the Custom Class!)
# ==========================================
# We use the same class as training, but enable the GUI
env = SumoTrafficEnv(sumo_cfg_file=config_file, use_gui=True)

# ==========================================
# 4. LOAD THE MODEL
# ==========================================
if not os.path.exists(model_path):
    print(f"❌ Error: Model not found at {model_path}")
    exit()

print(f"✅ Loading model from: {model_path}")
model = PPO.load(model_path)

# ==========================================
# 5. RUN THE SIMULATION
# ==========================================
print("🚀 Starting simulation... Check the SUMO window!")
obs, info = env.reset()
done = False
truncated = False

while not done and not truncated:
    # deterministic=True ensures the model uses its best learned path
    action, _states = model.predict(obs, deterministic=True)
    
    obs, reward, done, truncated, info = env.step(action)

env.close()
print("🏁 Simulation finished.")