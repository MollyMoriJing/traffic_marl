"""
Cooperative Q-Learning Experiment
===================================

This script trains cooperative Q-learning agents.
Agents share neighbor congestion information for better coordination.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from env.traffic_env import make_env
from agents.cooperative_q import MultiAgentCooperativeQLearning
from utils.logger import Logger
from utils.plot import plot_learning_curve, plot_queue_metrics
from tqdm import tqdm


def run_cooperative_rl(num_episodes=500,
                      num_intersections=3,
                      max_steps=500,
                      learning_rate=0.1,
                      discount_factor=0.95,
                      epsilon=1.0,
                      epsilon_decay=0.995,
                      epsilon_min=0.01):
    """
    Run cooperative Q-learning experiment.
    
    Args:
        num_episodes (int): Number of training episodes
        num_intersections (int): Number of intersections
        max_steps (int): Maximum steps per episode
        learning_rate (float): Learning rate
        discount_factor (float): Discount factor
        epsilon (float): Initial exploration rate
        epsilon_decay (float): Epsilon decay rate
        epsilon_min (float): Minimum epsilon
    """
    print("="*70)
    print("COOPERATIVE Q-LEARNING EXPERIMENT")
    print("="*70)
    print(f"Configuration:")
    print(f"  Episodes: {num_episodes}")
    print(f"  Intersections: {num_intersections}")
    print(f"  Max Steps: {max_steps}")
    print(f"  Learning Rate: {learning_rate}")
    print(f"  Discount Factor: {discount_factor}")
    print(f"  Initial Epsilon: {epsilon}")
    print(f"  Communication: Enabled (neighbor queue info)")
    print("="*70)
    
    # Create environment
    env = make_env(num_intersections=num_intersections, max_steps=max_steps)
    
    # Create multi-agent cooperative Q-learning system
    state_dim = env.get_state_dim(cooperative=True)
    action_dim = env.get_action_dim()
    
    multi_agent = MultiAgentCooperativeQLearning(
        num_agents=num_intersections,
        state_dim=state_dim,
        action_dim=action_dim,
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min
    )
    
    # Create logger
    logger = Logger(log_dir='logs', experiment_name='cooperative_ql')
    
    # Training loop
    for episode in tqdm(range(num_episodes), desc="Training"):
        state_dict = env.reset()
        cooperative_states = state_dict['cooperative_states']
        
        episode_reward = 0
        done = False
        
        while not done:
            # Select actions using cooperative states
            actions = multi_agent.select_actions(cooperative_states, training=True)
            
            # Environment step
            next_state_dict, rewards, done, info = env.step(actions)
            next_cooperative_states = next_state_dict['cooperative_states']
            
            # Update agents
            multi_agent.update(cooperative_states, actions, rewards, 
                             next_cooperative_states, done)
            
            # Accumulate rewards
            episode_reward += sum(rewards)
            
            # Update state
            cooperative_states = next_cooperative_states
        
        # Decay epsilon
        multi_agent.decay_epsilon()
        
        # Get statistics
        stats = info['statistics']
        total_reward = episode_reward
        avg_reward = total_reward / num_intersections
        current_epsilon = multi_agent.agents[0].epsilon
        
        # Log metrics
        logger.log_episode(
            episode=episode,
            total_reward=total_reward,
            avg_reward=avg_reward,
            total_vehicles=stats['total_vehicles'],
            avg_queue=stats['avg_queue_length'],
            max_queue=stats['max_queue_length'],
            epsilon=current_epsilon
        )
        
        # Print progress
        if (episode + 1) % 20 == 0:
            logger.print_episode(
                episode=episode,
                total_reward=total_reward,
                avg_reward=avg_reward,
                total_vehicles=stats['total_vehicles'],
                avg_queue=stats['avg_queue_length'],
                max_queue=stats['max_queue_length'],
                epsilon=current_epsilon
            )
    
    # Save results
    logger.save()
    
    print("\n" + "="*70)
    print("EXPERIMENT COMPLETED")
    print("="*70)
    print(f"Final epsilon: {multi_agent.agents[0].epsilon:.4f}")
    print(f"Q-table sizes: {[len(agent.q_table) for agent in multi_agent.agents]}")
    
    return logger.get_metrics()


if __name__ == "__main__":
    metrics = run_cooperative_rl(
        num_episodes=500,
        num_intersections=3,
        max_steps=500,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01
    )
    
    print("\nCooperative Q-learning experiment completed successfully!")
    
    # Generate plots
    print("\nGenerating plots...")
    import os
    os.makedirs('plots', exist_ok=True)
    
    plot_learning_curve(
        {'Cooperative Q-Learning': metrics},
        save_path='plots/cooperative_ql_reward.png',
        title='Cooperative Q-Learning: Reward vs Episode'
    )
    
    plot_queue_metrics(
        {'Cooperative Q-Learning': metrics},
        save_path='plots/cooperative_ql_queues.png',
        title='Cooperative Q-Learning: Queue Metrics'
    )
    
    print("Plots saved to plots/ directory")




