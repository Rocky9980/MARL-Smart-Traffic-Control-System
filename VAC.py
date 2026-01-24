import traci
import os
import sys

# --- CONFIGURATION ---
# Ensure these match your actual file paths
NET_FILE = 'banashankari.net.xml'
ROUTE_FILE = 'banashankari.rou.xml'
STEPS = 3700  # Run for same duration as your AI training (usually 1.5 hours/5400 steps)

def run_vac():
    # Check if files exist
    if not os.path.exists(NET_FILE) or not os.path.exists(ROUTE_FILE):
        print("Error: Files not found. Check your paths.")
        return

    # Start SUMO with GUI
    sumo_cmd = [
        "sumo-gui",
        "-n", NET_FILE,
        "-r", ROUTE_FILE,
        "--start",              # Auto-start simulation
        "--quit-on-end",        # Close window when done
        "--step-length", "1.0", # 1 second per step
        "--no-step-log", "true" # Less clutter in console
    ]

    print("Starting VAC (Actuated) Simulation...")
    traci.start(sumo_cmd)

    total_system_waiting_time = 0
    step = 0

    while step < STEPS:
        # Advance simulation
        traci.simulationStep()
        
        # --- METRIC CALCULATION ---
        # Get list of all car IDs currently in the network
        vehicle_ids = traci.vehicle.getIDList()
        
        # Sum up waiting time (seconds standing still) for all cars this second
        # This is roughly equivalent to the 'negative reward' the AI tries to minimize
        step_waiting = sum([traci.vehicle.getWaitingTime(vid) for vid in vehicle_ids])
        total_system_waiting_time += step_waiting

        step += 1

    print("="*40)
    print("VAC SIMULATION RESULTS")
    print("="*40)
    print(f"Total Steps: {step}")
    print(f"Total Accumulated Waiting Time: {total_system_waiting_time:.2f} seconds")
    print("="*40)
    
    traci.close()

if __name__ == "__main__":
    run_vac()