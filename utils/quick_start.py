"""
Quick Start Demo
================

This script provides a quick demo of the traffic environment.
Run this to verify installation and see the environment in action.
"""

import numpy as np
from env.traffic_env import make_env


def demo_environment():
    """
    Demonstrate the traffic environment with random actions.
    """
    print("="*70)
    print("TRAFFIC MARL ENVIRONMENT - QUICK START DEMO")
    print("="*70)
    print("\nThis demo shows the environment running with random actions.")
    print("For training experiments, run scripts in the experiments/ folder.\n")
    print("="*70)
    
    # Create environment
    env = make_env(num_intersections=3, max_steps=100)
    
    print(f"\nEnvironment created:")
    print(f"  Intersections: {env.num_intersections}")
    print(f"  State dimension: {env.state_dim}")
    print(f"  Action dimension: {env.action_dim}")
    print(f"  Max steps: {env.max_steps}")
    
    # Reset environment
    state_dict = env.reset()
    print(f"\nEnvironment reset. Starting simulation...")
    
    # Run a few steps
    total_reward = 0
    for step in range(20):
        # Random actions
        actions = env.sample_action()
        
        # Step environment
        next_state_dict, rewards, done, info = env.step(actions)
        
        total_reward += sum(rewards)
        
        # Render every 5 steps
        if step % 5 == 0:
            env.render()
        
        if done:
            break
        
        state_dict = next_state_dict
    
    print(f"\nDemo completed!")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Final statistics: {info['statistics']}")
    
    print("\n" + "="*70)
    print("NEXT STEPS:")
    print("="*70)
    print("1. Run fixed baseline:       python experiments/run_fixed_baseline.py")
    print("2. Run independent RL:       python experiments/run_independent_rl.py")
    print("3. Run cooperative RL:       python experiments/run_cooperative_rl.py")
    print("4. Run shared policy:        python experiments/run_shared_policy.py")
    print("5. Compare all methods:      python experiments/compare_all_methods.py")
    print("="*70 + "\n")


if __name__ == "__main__":
    np.random.seed(42)
    demo_environment()




