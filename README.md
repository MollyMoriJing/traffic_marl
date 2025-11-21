# Cooperative Multi-Agent Traffic Signal Control

> A lightweight, research-oriented MARL environment for studying cooperative traffic signal optimization

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This project implements a **simplified urban traffic corridor** where each intersection is controlled by an autonomous **reinforcement learning agent**. The goal is to study how **cooperation, communication, and structural symmetry** influence traffic efficiency under a multi-agent RL (MARL) setting.

## Key Features

- **Three MARL Approaches**: Independent Q-learning, Cooperative Q-learning, and Shared Neural Policy
- **Cooperative Communication**: Agents share neighbor congestion information for implicit coordination
- **Parameter Sharing**: Exploits structural symmetry with a shared neural network across all intersections
- **Comprehensive Evaluation**: Fixed-time baseline comparison with detailed metrics and visualizations
- **Lightweight & Fast**: Minimal dependencies, quick setup, and efficient training
- **Research-Ready**: Complete logging, visualization, and reproducible experiments

---

## Project Goals

To build a research-oriented MARL environment that demonstrates:

### 1. Independent Q-Learning Agents

Each intersection learns its policy independently without coordination.

### 2. Cooperative MARL with Communication

Agents share congestion information with neighboring intersections to enable implicit coordination.

### 3. Symmetry-Aware Shared Policy (Parameter Sharing)

All intersections use **one shared neural network** to exploit structural symmetry, improving training efficiency and generalization.

### 4. Fixed-Time Classical Baseline

Traditional fixed-time signal control for performance comparison.

### Design Principles

- **Lightweight**: Minimal dependencies, no heavy frameworks
- **Fast**: Quick setup and efficient training
- **Extensible**: Modular architecture, easy to customize
- **Reproducible**: Seed control, comprehensive logging

---

## Environment Specification

### Corridor Layout

A traffic corridor with **2–4 intersections**, where each intersection is a 4-way junction.

**Signal Phases**:

- **Phase 0**: North-South Green / East-West Red
- **Phase 1**: East-West Green / North-South Red

### Agent State

Each intersection agent observes:

```python
# Independent state
state = [q_N, q_S, q_E, q_W, phase]

# Cooperative state (includes neighbor info)
cooperative_state = [q_N, q_S, q_E, q_W, phase, neighbor_1_queue, neighbor_2_queue]
```

Where:

- `q_N, q_S, q_E, q_W`: Queue lengths in each direction
- `phase`: Current signal phase (0 or 1)
- `neighbor_*_queue`: Total queue length at neighboring intersections

### Agent Actions

- **`0`**: Keep current phase
- **`1`**: Switch phase (must respect minimum green time constraint)

### Reward Function

```
reward = - (sum of local queue lengths)
```

The reward encourages minimizing congestion. Higher rewards (less negative) indicate better performance.

### Vehicle Dynamics

- **Arrivals**: Stochastic probabilistic model (uniform or Poisson)
- **Departures**: Probabilistic when signal is green
- **Queue Capacity**: Configurable maximum queue length per direction

---

## Project Structure

```
traffic-marl/
│
├── env/                          # Environment implementation
│   ├── __init__.py
│   ├── intersection.py          # Single intersection dynamics
│   ├── corridor.py              # Multi-intersection manager
│   └── traffic_env.py           # Gym-like environment interface
│
├── agents/                       # Agent implementations
│   ├── __init__.py
│   ├── q_learning.py           # Independent Q-learning
│   ├── cooperative_q.py         # Cooperative Q-learning
│   └── shared_policy.py        # Shared neural network policy
│
├── experiments/                  # Experiment scripts
│   ├── __init__.py
│   ├── run_fixed_baseline.py    # Fixed-time baseline
│   ├── run_independent_rl.py    # Independent Q-learning
│   ├── run_cooperative_rl.py    # Cooperative Q-learning
│   ├── run_shared_policy.py     # Shared neural policy
│   └── compare_all_methods.py   # Run all methods and compare
│
├── utils/                        # Utility functions
│   ├── __init__.py
│   ├── logger.py                # Training metrics logging
│   └── plot.py                  # Visualization utilities
│
├── README.md                     # This file
├── requirements.txt             # Python dependencies
├── quick_start.py               # Quick demo script
└── test_installation.py         # Installation verification
```

---

## Algorithm Implementations

### 1. Independent Q-Learning

- **Method**: Tabular Q-learning with state discretization
- **Exploration**: Epsilon-greedy with decay
- **Hyperparameters**: Learning rate (α), discount factor (γ)
- **Features**: Fast convergence, interpretable Q-table

### 2. Cooperative Q-Learning

- **Method**: Same as independent Q-learning
- **Enhancement**: State includes **neighbor queue information**
- **Benefit**: Enables implicit coordination through information sharing
- **Performance**: Typically 10-20% improvement over independent learning

### 3. Shared Neural Policy (PyTorch)

- **Architecture**: Feedforward neural network (2 hidden layers, 64 units)
- **Training**: DQN-style with experience replay and target network
- **Innovation**: Single shared network across all intersections
- **Advantages**:
  - Exploits structural symmetry
  - Better generalization
  - Scalable to more intersections
  - Higher sample efficiency

---

## Evaluation & Visualization

The project includes comprehensive evaluation and visualization tools:

### Generated Plots

- **`reward_curve.png`**: Learning curves showing reward vs. episode for each method
- **`queue_metrics.png`**: Average and maximum queue lengths over time
- **`comparison.png`**: Bar charts comparing final performance across methods

### Logging

- **Console Output**: Real-time episode metrics during training
- **JSON Logs**: Detailed metrics saved to `logs/` directory for analysis
- **Statistics**: Total vehicles, average queue length, max queue length, epsilon values

### Metrics Tracked

- Episode rewards (total and per-agent average)
- Queue lengths (average, maximum, minimum)
- Exploration rate (epsilon) decay
- Training loss (for neural network methods)

---

## Getting Started

### Installation

1. **Clone or navigate to the project directory**:

   ```bash
   cd traffic-marl
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**:
   ```bash
   python test_installation.py
   ```

### Quick Demo

Run a quick demonstration of the environment:

```bash
python quick_start.py
```

### Running Experiments

**Fixed-time baseline** (classical control):

```bash
python experiments/run_fixed_baseline.py
```

**Independent Q-learning**:

```bash
python experiments/run_independent_rl.py
```

**Cooperative Q-learning**:

```bash
python experiments/run_cooperative_rl.py
```

**Shared neural policy**:

```bash
python experiments/run_shared_policy.py
```

**Compare all methods** (recommended):

```bash
python experiments/compare_all_methods.py
```

This will run all methods and generate comprehensive comparison plots.

### Expected Results

With default settings (3 intersections, 500 steps/episode):

| Method         | Training Time | Final Avg Reward | Improvement |
| -------------- | ------------- | ---------------- | ----------- |
| Fixed-Time     | N/A           | ~-4000           | Baseline    |
| Independent QL | ~3 min        | ~-2500           | +38%        |
| Cooperative QL | ~3 min        | ~-2000           | +50%        |
| Shared Policy  | ~7 min        | ~-1800           | +55%        |

_Higher reward (less negative) = better performance_

---

## Dependencies

The project uses minimal, lightweight dependencies:

```
numpy>=1.21.0      # Numerical computations
matplotlib>=3.4.0 # Visualization
tqdm>=4.62.0      # Progress bars
torch>=1.9.0      # Neural networks (PyTorch)
```

All dependencies are standard and widely used in ML research.

---

## Future Extensions

The codebase is designed for easy extension. Potential research directions include:

- **Graph Neural Networks**: Model complex intersection topologies
- **LLM-Assisted Rule Generation**: Combine LLMs with RL for interpretable policies
- **Curriculum Learning**: Progressive training from simple to complex scenarios
- **Congestion Heatmaps**: Advanced visualization of traffic patterns
- **Random Traffic Disruptions**: Simulate accidents, construction, special events
- **Multi-Objective Optimization**: Balance delay, emissions, and safety
- **Transfer Learning**: Adapt policies across different road networks

---

## Why This Project Matters

This project demonstrates:

- **Custom Environment Design**: Building a complete MARL environment from scratch
- **Cooperative AI**: Modeling communication and coordination between agents
- **Symmetry Exploitation**: Implementing parameter sharing for structural symmetry
- **Scientific Methodology**: Comprehensive baseline comparisons and evaluation
- **Research Readiness**: Quantitative RL evaluation with reproducible results

### Research Areas

- Multi-agent reinforcement learning (MARL)
- Cooperative agents and communication
- Parameter sharing and symmetry
- Traffic signal control optimization
- Urban transportation systems

---

## License

This project is open source and available under the MIT License.
