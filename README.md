# MARL Smart Traffic Control System (Banashankari Junction)

## Project Overview
This project implements a Multi-Agent Reinforcement Learning (MARL) framework to optimize traffic signal timings in the Banashankari locality, Bengaluru. 
The system replaces traditional static traffic timers with an AI-driven approach that adapts in real-time to traffic density, significantly reducing congestion and average waiting times.

The core logic utilizes Proximal Policy Optimization (PPO) agents trained within a SUMO (Simulation of Urban MObility) environment to control seven interconnected intersections simultaneously.

## Key Features

- Adaptive Traffic Control: The AI monitors queue lengths and waiting times to dynamically switch signal phases, prioritizing high-density lanes.
- Emergency Vehicle Preemption (EVP): Includes a safety-critical override system that detects ambulances and automatically creates a green corridor,
  ensuring zero delay for emergency services.
- Realistic Simulation: Built on a digital twin of the Banashankari road network using real-world OpenStreetMap (OSM) data.
- Heavy Traffic Validation: The model has been stress-tested against generated saturation-level traffic flows to ensure robustness during peak hours.

## Technical Architecture

- Algorithm: Proximal Policy Optimization (PPO)
- Simulation Engine: SUMO v1.18+
- Interface: TraCI (Traffic Control Interface) & Gymnasium
- Machine Learning Library: Stable Baselines3 (PyTorch)

## Repository Structure

- SumoTrafficEnv.py: The custom Gymnasium environment wrapper that connects the Python learning agent to the SUMO simulation.
- models/: Contains the trained PPO model files (trained over 800,000 timesteps).
- banashankari.net.xml: The network topology file representing the road structure.
- heavy_traffic.rou.xml: Traffic demand files generated for stress testing.
- test_model.py: The main script to run the simulation using the trained AI agent.
- ai_vs_vac.py: A comparison script that benchmarks the AI against a standard Vehicle Actuated Controller.

## Installation and Setup

1. Prerequisites:
   Ensure you have Python 3.8+ and SUMO installed and added to your system path.

2. Install Python Dependencies:
   pip install gymnasium stable-baselines3 sumo-rl libsumo shimmy

3. Clone the Repository:
   git clone https://github.com/Rocky9980/MARL-Smart-Traffic-Control-System.git
   cd MARL-Smart-Traffic-Control-System

## How to Run

To run the AI simulation with the graphical interface:
python test_model.py

To run the comparison benchmark (AI vs. Traditional Signal):
python ai_vs_vac.py

To generate new random traffic patterns:
python generate_traffic.py

## Performance Results

The system was evaluated against a standard fixed-time controller over 4000 simulation steps.
- Baseline Waiting Time: ~3.9M cumulative seconds (High Congestion)
- AI Model Waiting Time: Significantly lower cumulative delay.
- Conclusion: The PPO agent successfully learned to coordinate traffic flows, preventing gridlock scenarios that occurred in the baseline tests.

## Future Scope

- Integration of V2X (Vehicle-to-Everything) communication for more precise state estimation.
- Expansion of the network to include neighboring localities for city-wide optimization.
- Real-world deployment using computer vision feeds as input sensors.

## License
This project is for academic and research purposes.
