import pandas as pd
import os
import glob

# 1. SETUP
# Path to the folder where 'monitor.csv' lives
log_dir = "logs" 

# Find the monitor file (usually '0.monitor.csv' or just 'monitor.csv')
monitor_files = glob.glob(os.path.join(log_dir, "**", "*monitor.csv"), recursive=True)

if len(monitor_files) > 0:
    monitor_path = monitor_files[0]
    print(f"Reading file: {monitor_path}")
    
    # 2. LOAD DATA
    # skiprows=1 is crucial because the first line is metadata (#{"t_start"...})
    df = pd.read_csv(monitor_path, skiprows=1)

    # 3. CALCULATE ROLLING AVERAGE
    # We use a window of 50 episodes to smooth out the noise and find the true "best" behavior
    df['rolling_reward'] = df['r'].rolling(window=50).mean()
    
    # Calculate cumulative steps (to match your checkpoint filenames)
    df['total_timesteps'] = df['l'].cumsum()

    # 4. FIND THE PEAK
    # Find the row with the highest rolling average reward
    best_row_idx = df['rolling_reward'].idxmax()
    best_row = df.iloc[best_row_idx]

    best_reward = best_row['rolling_reward']
    best_step = int(best_row['total_timesteps'])

    print("\n-------------------------------------------------")
    print(f"🏆 BEST MODEL PERFORMANCE FOUND")
    print(f"   Average Reward: {best_reward:.2f}")
    print(f"   Occurred at Step: {best_step}")
    print("-------------------------------------------------")

    # 5. LOCATE THE FILE
    # Round to the nearest 10,000 to match your save frequency
    closest_checkpoint = round(best_step / 10000) * 10000
    print(f"📂 You should load the checkpoint file closest to step: {closest_checkpoint}")
    print(f"   Target File: models/rl_model_{closest_checkpoint}_steps.zip")
    print("-------------------------------------------------")

else:
    print("❌ Could not find any .monitor.csv file. Check your log_dir path.")