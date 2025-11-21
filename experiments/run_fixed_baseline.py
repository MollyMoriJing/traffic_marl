"""
Fixed-Time Baseline Experiment
================================

This script runs a fixed-time signal control baseline for comparison.
Each intersection switches phases at fixed intervals.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from env.traffic_env import make_env
from utils.logger import Logger
from tqdm import tqdm


class FixedTimeController:
    """
    Fixed-time signal controller.
    
    Switches signal phase at fixed intervals.
    """
    
    def __init__(self, cycle_length=20):
        """
        Initialize fixed-time controller.
        
        Args:
            cycle_length (int): Steps before switching phase
        """
        self.cycle_length = cycle_length
        self.counters = []
    
    def reset(self, num_agents):
        """Reset counters for all agents."""
        self.counters = [0] * num_agents
    
    def select_actions(self, states):
        """
        Select actions based on fixed cycle.
        
        Args:
            states (list): Current states (not used)
        
        Returns:
            list: Actions for each agent
        """
        actions = []
        for i in range(len(states)):
            self.counters[i] += 1
            if self.counters[i] >= self.cycle_length:
                actions.append(1)  # Switch
                self.counters[i] = 0
            else:
                actions.append(0)  # Keep
        return actions


def run_fixed_baseline(num_episodes=300, 
                      num_intersections=3,
                      max_steps=500,
                      cycle_length=20):
    """
    Run fixed-time baseline experiment.
    
    Args:
        num_episodes (int): Number of episodes
        num_intersections (int): Number of intersections
        max_steps (int): Maximum steps per episode
        cycle_length (int): Fixed cycle length
    """
    print("="*70)
    print("FIXED-TIME BASELINE EXPERIMENT")
    print("="*70)
    print(f"Configuration:")
    print(f"  Episodes: {num_episodes}")
    print(f"  Intersections: {num_intersections}")
    print(f"  Max Steps: {max_steps}")
    print(f"  Cycle Length: {cycle_length}")
    print("="*70)
    
    # Create environment
    env = make_env(num_intersections=num_intersections, max_steps=max_steps)
    
    # Create controller
    controller = FixedTimeController(cycle_length=cycle_length)
    
    # Create logger
    logger = Logger(log_dir='logs', experiment_name='fixed_baseline')
    
    # Training loop
    for episode in tqdm(range(num_episodes), desc="Training"):
        state_dict = env.reset()
        controller.reset(num_intersections)
        
        episode_reward = 0
        done = False
        
        while not done:
            # Select actions
            actions = controller.select_actions(state_dict['states'])
            
            # Environment step
            next_state_dict, rewards, done, info = env.step(actions)
            
            # Accumulate rewards
            episode_reward += sum(rewards)
            
            # Update state
            state_dict = next_state_dict
        
        # Get final statistics
        stats = info['statistics']
        total_reward = episode_reward
        avg_reward = total_reward / num_intersections
        
        # Log metrics
        logger.log_episode(
            episode=episode,
            total_reward=total_reward,
            avg_reward=avg_reward,
            total_vehicles=stats['total_vehicles'],
            avg_queue=stats['avg_queue_length'],
            max_queue=stats['max_queue_length']
        )
        
        # Print progress
        if (episode + 1) % 20 == 0:
            logger.print_episode(
                episode=episode,
                total_reward=total_reward,
                avg_reward=avg_reward,
                total_vehicles=stats['total_vehicles'],
                avg_queue=stats['avg_queue_length'],
                max_queue=stats['max_queue_length']
            )
    
    # Save results
    logger.save()
    
    print("\n" + "="*70)
    print("EXPERIMENT COMPLETED")
    print("="*70)
    
    return logger.get_metrics()


if __name__ == "__main__":
    metrics = run_fixed_baseline(
        num_episodes=300,
        num_intersections=3,
        max_steps=500,
        cycle_length=20
    )
    
    print("\nFixed-time baseline experiment completed successfully!")




