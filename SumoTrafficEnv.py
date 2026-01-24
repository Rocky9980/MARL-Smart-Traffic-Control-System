import gymnasium as gym
from gymnasium import spaces
import traci
import sumolib
import numpy as np
import os
import sys

class SumoTrafficEnv(gym.Env):
    def __init__(self, sumo_cfg_file="banashankari.sumocfg", use_gui=False):
        super(SumoTrafficEnv, self).__init__()

        self.sumo_cfg = sumo_cfg_file
        self.use_gui = use_gui
        self.run_count = 0
        self.seconds_per_action = 10 
        
        # Check SUMO_HOME
        if 'SUMO_HOME' in os.environ:
            tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
            sys.path.append(tools)
        else:
            sys.exit("please declare environment variable 'SUMO_HOME'")

        # --- AUTO-DETECT NETWORK ---
        # Start a quick simulation to read network data
        sumoCmd = ["sumo", "-c", self.sumo_cfg, "--no-step-log", "true", "--no-warnings", "true"]
        traci.start(sumoCmd)
        
        self.tls_ids = traci.trafficlight.getIDList()
        print(f"✅ Detected {len(self.tls_ids)} Traffic Lights: {self.tls_ids}")
        
        # Define Action Space: Allow up to 8 phases to be safe
        # The logic in step() will handle it if the real light only has 3 or 4.
        self.action_space = spaces.MultiDiscrete([8] * len(self.tls_ids))

        # Define Observation Space
        self.observation_space = spaces.Box(
            low=0, 
            high=np.inf, 
            shape=(len(self.tls_ids) * 3,), 
            dtype=np.float32
        )

        traci.close()
        self.tls_phase_limits = {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        if self.run_count > 0:
            try:
                traci.close()
            except:
                pass

        # Start SUMO
        sumoCmd = [
            "sumo-gui" if self.use_gui else "sumo",
            "-c", self.sumo_cfg,
            "--no-step-log", "true",
            "--waiting-time-memory", "3600",
            "--no-warnings", "true"
        ]
        
        traci.start(sumoCmd)
        self.run_count += 1
        self.steps = 0

        # Detect actual phases
        self.tls_phase_limits = {}
        for tls_id in self.tls_ids:
            logic = traci.trafficlight.getAllProgramLogics(tls_id)[0]
            self.tls_phase_limits[tls_id] = len(logic.phases)
        
        return self._get_observation(), {}

    def step(self, action):
        # 1. Apply actions
        for i, tls_id in enumerate(self.tls_ids):
            requested_phase = int(action[i])
            max_phases = self.tls_phase_limits[tls_id]
            # Modulo operator ensures we never crash even if action > max_phases
            safe_phase = requested_phase % max_phases
            traci.trafficlight.setPhase(tls_id, safe_phase)

        # 2. Advance simulation
        total_reward = 0
        for _ in range(self.seconds_per_action):
            traci.simulationStep()
            self.steps += 1
            # We add the reward for EVERY second to capture total wait time correctly
            total_reward += self._compute_reward()

        obs = self._get_observation()
        
        terminated = self.steps >= 5000
        truncated = False
        
        return obs, total_reward, terminated, truncated, {}

    def _get_observation(self):
        obs = []
        for tls_id in self.tls_ids:
            lanes = traci.trafficlight.getControlledLanes(tls_id)
            queue = 0
            speed = 0
            waiting = 0
            
            for lane in lanes:
                queue += traci.lane.getLastStepHaltingNumber(lane)
                speed += traci.lane.getLastStepMeanSpeed(lane)
                waiting += traci.lane.getWaitingTime(lane)
            
            avg_speed = speed / len(lanes) if lanes else 0
            obs.extend([queue, avg_speed, waiting])
            
        return np.array(obs, dtype=np.float32)

    def _compute_reward(self):
        total_waiting_time = 0
        total_emissions = 0
        
        for tls_id in self.tls_ids:
            lanes = traci.trafficlight.getControlledLanes(tls_id)
            for lane in lanes:
                total_waiting_time += traci.lane.getWaitingTime(lane)
                total_emissions += traci.lane.getCO2Emission(lane)

        # Normalize
        norm_wait = total_waiting_time / 1000.0
        norm_emit = total_emissions / 100000.0 

        # Weights: 90% Flow, 10% Carbon
        alpha = 0.9
        beta = 0.1
        
        return - (alpha * norm_wait) - (beta * norm_emit)

    def close(self):
        traci.close()