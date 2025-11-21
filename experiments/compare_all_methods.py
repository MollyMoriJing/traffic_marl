"""
Compare All Methods
====================

This script runs all methods and creates comparison plots.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from run_fixed_baseline import run_fixed_baseline
from run_independent_rl import run_independent_rl
from run_cooperative_rl import run_cooperative_rl
from run_shared_policy import run_shared_policy
from utils.plot import create_summary_plots
import time


def run_all_experiments(num_episodes=300, num_intersections=3, max_steps=500):
    """
    Run all experiments and generate comparison plots.
    
    Args:
        num_episodes (int): Number of episodes per method
        num_intersections (int): Number of intersections
        max_steps (int): Maximum steps per episode
    """
    print("\n" + "="*70)
    print("RUNNING ALL EXPERIMENTS - COMPREHENSIVE COMPARISON")
    print("="*70)
    print(f"Configuration:")
    print(f"  Episodes per method: {num_episodes}")
    print(f"  Intersections: {num_intersections}")
    print(f"  Max steps per episode: {max_steps}")
    print("="*70 + "\n")
    
    results = {}
    
    # 1. Fixed-time baseline
    print("\n[1/4] Running Fixed-Time Baseline...")
    start_time = time.time()
    results['Fixed-Time'] = run_fixed_baseline(
        num_episodes=num_episodes,
        num_intersections=num_intersections,
        max_steps=max_steps,
        cycle_length=20
    )
    elapsed = time.time() - start_time
    print(f"Completed in {elapsed:.2f} seconds\n")
    
    # 2. Independent Q-Learning
    print("\n[2/4] Running Independent Q-Learning...")
    start_time = time.time()
    results['Independent Q-Learning'] = run_independent_rl(
        num_episodes=num_episodes,
        num_intersections=num_intersections,
        max_steps=max_steps,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01
    )
    elapsed = time.time() - start_time
    print(f"Completed in {elapsed:.2f} seconds\n")
    
    # 3. Cooperative Q-Learning
    print("\n[3/4] Running Cooperative Q-Learning...")
    start_time = time.time()
    results['Cooperative Q-Learning'] = run_cooperative_rl(
        num_episodes=num_episodes,
        num_intersections=num_intersections,
        max_steps=max_steps,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01
    )
    elapsed = time.time() - start_time
    print(f"Completed in {elapsed:.2f} seconds\n")
    
    # 4. Shared Policy Neural MARL
    print("\n[4/4] Running Shared Policy Neural MARL...")
    start_time = time.time()
    results['Shared Policy'] = run_shared_policy(
        num_episodes=num_episodes,
        num_intersections=num_intersections,
        max_steps=max_steps,
        hidden_dim=64,
        learning_rate=0.001,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01,
        buffer_capacity=10000,
        batch_size=32,
        target_update_freq=100
    )
    elapsed = time.time() - start_time
    print(f"Completed in {elapsed:.2f} seconds\n")
    
    # Generate comparison plots
    print("\n" + "="*70)
    print("GENERATING COMPARISON PLOTS")
    print("="*70)
    create_summary_plots(results, output_dir='plots/comparison')
    
    # Print final comparison
    print("\n" + "="*70)
    print("FINAL PERFORMANCE COMPARISON (Last 50 Episodes)")
    print("="*70)
    print(f"{'Method':<25} {'Avg Reward':>12} {'Avg Queue':>12}")
    print("-"*70)
    
    for method_name, metrics in results.items():
        avg_reward = sum(metrics['avg_reward'][-50:]) / 50
        avg_queue = sum(metrics['avg_queue_length'][-50:]) / 50
        print(f"{method_name:<25} {avg_reward:>12.2f} {avg_queue:>12.2f}")
    
    print("="*70)
    print("\n✓ All experiments completed successfully!")
    print("✓ Plots saved to: plots/comparison/")
    print("✓ Logs saved to: logs/")
    print("="*70 + "\n")
    
    return results


if __name__ == "__main__":
    results = run_all_experiments(
        num_episodes=300,
        num_intersections=3,
        max_steps=500
    )




