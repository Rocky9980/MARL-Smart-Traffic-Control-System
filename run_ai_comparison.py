import gymnasium as gym
from stable_baselines3 import PPO
import os
import sys
import traci  # Required for the specific VAC metric calculation

# 1. IMPORT YOUR CUSTOM ENV CLASS
from SumoTrafficEnv import SumoTrafficEnv  

# ==========================================
# 2. CONFIGURATION & VAC BASELINE
# ==========================================
model_path = "models/810000.zip"   # Update path if needed
config_file = "banashankari.sumocfg"

# 🔴 ENTER YOUR VAC RESULTS HERE 🔴
# (The number you got from the previous script)
VAC_TOTAL_ACCUMULATED_WAITING_TIME = 3840563.00 

# ==========================================
# 3. SETUP SIMULATION
# ==========================================
# Initialize your custom environment with GUI
env = SumoTrafficEnv(sumo_cfg_file=config_file, use_gui=True)

# Load the PPO Model
if not os.path.exists(model_path):
    print(f"❌ Error: Model not found at {model_path}")
    sys.exit()

print(f"✅ Loading model from: {model_path}")
model = PPO.load(model_path)

# ==========================================
# 4. RUN AI LOOP WITH VAC LOGIC
# ==========================================
print("🚀 Starting AI Simulation...")
obs, info = env.reset()
done = False
truncated = False

ai_accumulated_waiting_time = 0
step = 0

while not done and not truncated:
    
    # --- 🛑 ADDED: STOP AT 3600 SECONDS (1 HOUR) 🛑 ---
    # We check the real simulation time to ensure fair comparison
    try:
        current_time = traci.simulation.getTime()
        if current_time >= 3600:
            print(f"⏰ Time limit reached ({current_time}s). Stopping simulation.")
            break
    except:
        pass
    # --------------------------------------------------

    # 1. AI Predicts Action
    # deterministic=True ensures the model uses its best learned path
    action, _states = model.predict(obs, deterministic=True)
    
    # 2. Step the Environment
    obs, reward, done, truncated, info = env.step(action)
    
    # 3. 🟢 EXACT VAC LOGIC 🟢
    # We calculate the metric exactly how the VAC script did
    # so the comparison is fair.
    try:
        vehicle_ids = traci.vehicle.getIDList()
        # Sum waiting time of ALL vehicles currently in the map
        step_waiting = sum([traci.vehicle.getWaitingTime(vid) for vid in vehicle_ids])
        ai_accumulated_waiting_time += step_waiting
    except Exception:
        # Pass if traci is momentarily unavailable during reset/close
        pass
        
    step += 1

env.close()

# ==========================================
# 5. FINAL COMPARISON
# ==========================================
print("\n" + "="*40)
print("📊 FINAL RESULTS: AI vs VAC")
print("="*40)
print(f"🤖 AI Total Waiting Time:  {ai_accumulated_waiting_time:,.2f}")
print(f"🚦 VAC Total Waiting Time: {VAC_TOTAL_ACCUMULATED_WAITING_TIME:,.2f}")
print("-" * 40)

diff = VAC_TOTAL_ACCUMULATED_WAITING_TIME - ai_accumulated_waiting_time

if ai_accumulated_waiting_time < VAC_TOTAL_ACCUMULATED_WAITING_TIME:
    print(f"✅ SUCCESS: AI IS BETTER!")
    print(f"   The AI reduced waiting time by {diff:,.2f} units.")
else:
    print(f"❌ FAILURE: VAC IS BETTER.")
    print(f"   The AI caused {abs(diff):,.2f} more waiting time than VAC.")
print("="*40)