"""
Independent Q-Learning Experiment
===================================

This script trains independent Q-learning agents.
Each agent learns its own policy without coordination.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from env.traffic_env import make_env
from agents.q_learning import MultiAgentQLearning
from utils.logger import Logger
from utils.plot import plot_learning_curve, plot_queue_metrics
from tqdm import tqdm


def run_independent_rl(num_episodes=500,
                      num_intersections=3,
                      max_steps=500,
                      learning_rate=0.1,
                      discount_factor=0.95,
                      epsilon=1.0,
                      epsilon_decay=0.995,
                      epsilon_min=0.01):
    """
    Run independent Q-learning experiment.
    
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
    print("INDEPENDENT Q-LEARNING EXPERIMENT")
    print("="*70)
    print(f"Configuration:")
    print(f"  Episodes: {num_episodes}")
    print(f"  Intersections: {num_intersections}")
    print(f"  Max Steps: {max_steps}")
    print(f"  Learning Rate: {learning_rate}")
    print(f"  Discount Factor: {discount_factor}")
    print(f"  Initial Epsilon: {epsilon}")
    print("="*70)
    
    # Create environment
    env = make_env(num_intersections=num_intersections, max_steps=max_steps)
    
    # Create multi-agent Q-learning system
    state_dim = env.get_state_dim(cooperative=False)
    action_dim = env.get_action_dim()
    
    multi_agent = MultiAgentQLearning(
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
    logger = Logger(log_dir='logs', experiment_name='independent_ql')
    
    # Training loop
    for episode in tqdm(range(num_episodes), desc="Training"):
        state_dict = env.reset()
        states = state_dict['states']
        
        episode_reward = 0
        done = False
        
        while not done:
            # Select actions
            actions = multi_agent.select_actions(states, training=True)
            
            # Environment step
            next_state_dict, rewards, done, info = env.step(actions)
            next_states = next_state_dict['states']
            
            # Update agents
            multi_agent.update(states, actions, rewards, next_states, done)
            
            # Accumulate rewards
            episode_reward += sum(rewards)
            
            # Update state
            states = next_states
        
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
    metrics = run_independent_rl(
        num_episodes=500,
        num_intersections=3,
        max_steps=500,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01
    )
    
    print("\nIndependent Q-learning experiment completed successfully!")
    
    # Generate plots
    print("\nGenerating plots...")
    import os
    os.makedirs('plots', exist_ok=True)
    
    plot_learning_curve(
        {'Independent Q-Learning': metrics},
        save_path='plots/independent_ql_reward.png',
        title='Independent Q-Learning: Reward vs Episode'
    )
    
    plot_queue_metrics(
        {'Independent Q-Learning': metrics},
        save_path='plots/independent_ql_queues.png',
        title='Independent Q-Learning: Queue Metrics'
    )
    
    print("Plots saved to plots/ directory")




