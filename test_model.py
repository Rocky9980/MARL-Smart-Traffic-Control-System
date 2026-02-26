import gymnasium as gym
from stable_baselines3 import PPO
import os
import sys
import traci  # Required for direct SUMO access
import numpy as np

# 1. IMPORT YOUR CUSTOM ENV CLASS
from SumoTrafficEnv import SumoTrafficEnv  

# ==========================================
# 0. PREDICTION CLASS
# ==========================================
class TrafficPredictor:
    def __init__(self):
        self.incoming_data = {} 
        self.history_window = 300  
        self.prediction_horizon = 900 

    def detect_inflow(self):
        try:
            vehicle_ids = traci.vehicle.getIDList()
            current_time = traci.simulation.getTime()
            for vid in vehicle_ids:
                pos = traci.vehicle.getLanePosition(vid)
                lane_id = traci.vehicle.getLaneID(vid)
                edge_id = traci.lane.getEdgeID(lane_id)
                if pos < 10:
                    if edge_id not in self.incoming_data: self.incoming_data[edge_id] = []
                    if not self.incoming_data[edge_id] or self.incoming_data[edge_id][-1] != current_time:
                        self.incoming_data[edge_id].append(current_time)
        except Exception as e: pass

    def get_forecast(self):
        current_time = traci.simulation.getTime()
        total_predicted = 0
        for edge in list(self.incoming_data.keys()):
            self.incoming_data[edge] = [t for t in self.incoming_data[edge] if current_time - t < self.history_window]
            count_last_5_mins = len(self.incoming_data[edge])
            if count_last_5_mins > 0:
                flow_rate = count_last_5_mins / self.history_window
                total_predicted += (flow_rate * self.prediction_horizon)
        return int(total_predicted)

# ==========================================
# 2. CONFIGURATION
# ==========================================
model_path = "models/810000.zip"
config_file = "banashankari.sumocfg"

# ==========================================
# 3. SETUP ENVIRONMENT
# ==========================================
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
print("🚀 Starting simulation with PREDICTION MODULE...")

predictor = TrafficPredictor()
obs, info = env.reset()
done = False
truncated = False

while not done and not truncated:
    
    # --- 🛑 FOOLPROOF STOP CONDITION 🛑 ---
    # We ask SUMO directly: "What time is it?"
    sim_time = traci.simulation.getTime()
    
    if sim_time >= 3600:
        print(f"⏰ Simulation Time reached {sim_time}s (1 Hour). Stopping explicitly.")
        break
    
    # --- A. RUN PREDICTION LOGIC ---
    predictor.detect_inflow()
    
    # Print forecast roughly every 100 seconds (check sim_time)
    if int(sim_time) % 100 == 0 and int(sim_time) > 0:
        forecast = predictor.get_forecast()
        if forecast > 0:
            print(f"🔮 [T={sim_time:.0f}s] FORECAST: Expecting +{forecast} extra vehicles.")
    
    # --- B. RUN AI MODEL ---
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)

env.close()
print("🏁 Simulation finished successfully at 3600s.")