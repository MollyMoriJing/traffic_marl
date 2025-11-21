"""
Shared Policy Neural MARL Experiment
======================================

This script trains a shared neural network policy for all agents.
Exploits structural symmetry across intersections.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from env.traffic_env import make_env
from agents.shared_policy import SharedPolicyAgent
from utils.logger import Logger
from utils.plot import plot_learning_curve, plot_queue_metrics
from tqdm import tqdm


def run_shared_policy(num_episodes=500,
                     num_intersections=3,
                     max_steps=500,
                     hidden_dim=64,
                     learning_rate=0.001,
                     discount_factor=0.95,
                     epsilon=1.0,
                     epsilon_decay=0.995,
                     epsilon_min=0.01,
                     buffer_capacity=10000,
                     batch_size=32,
                     target_update_freq=100):
    """
    Run shared policy neural MARL experiment.
    
    Args:
        num_episodes (int): Number of training episodes
        num_intersections (int): Number of intersections
        max_steps (int): Maximum steps per episode
        hidden_dim (int): Hidden layer dimension
        learning_rate (float): Learning rate
        discount_factor (float): Discount factor
        epsilon (float): Initial exploration rate
        epsilon_decay (float): Epsilon decay rate
        epsilon_min (float): Minimum epsilon
        buffer_capacity (int): Replay buffer capacity
        batch_size (int): Training batch size
        target_update_freq (int): Target network update frequency
    """
    print("="*70)
    print("SHARED POLICY NEURAL MARL EXPERIMENT")
    print("="*70)
    print(f"Configuration:")
    print(f"  Episodes: {num_episodes}")
    print(f"  Intersections: {num_intersections}")
    print(f"  Max Steps: {max_steps}")
    print(f"  Hidden Dim: {hidden_dim}")
    print(f"  Learning Rate: {learning_rate}")
    print(f"  Discount Factor: {discount_factor}")
    print(f"  Initial Epsilon: {epsilon}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Buffer Capacity: {buffer_capacity}")
    print(f"  Policy: Shared neural network (exploits symmetry)")
    print("="*70)
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Create environment
    env = make_env(num_intersections=num_intersections, max_steps=max_steps)
    
    # Create shared policy agent
    state_dim = env.get_state_dim(cooperative=False)
    action_dim = env.get_action_dim()
    
    agent = SharedPolicyAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min,
        buffer_capacity=buffer_capacity,
        batch_size=batch_size,
        target_update_freq=target_update_freq
    )
    
    # Create logger
    logger = Logger(log_dir='logs', experiment_name='shared_policy')
    
    # Training loop
    for episode in tqdm(range(num_episodes), desc="Training"):
        state_dict = env.reset()
        states = state_dict['states']
        
        episode_reward = 0
        episode_losses = []
        done = False
        
        while not done:
            # Select actions for all agents
            actions = agent.select_actions_batch(states, training=True)
            
            # Environment step
            next_state_dict, rewards, done, info = env.step(actions)
            next_states = next_state_dict['states']
            
            # Store transitions for all agents
            agent.store_transitions_batch(states, actions, rewards, next_states, done)
            
            # Train the network
            loss = agent.train()
            if loss is not None:
                episode_losses.append(loss)
            
            # Accumulate rewards
            episode_reward += sum(rewards)
            
            # Update state
            states = next_states
        
        # Decay epsilon
        agent.decay_epsilon()
        
        # Get statistics
        stats = info['statistics']
        total_reward = episode_reward
        avg_reward = total_reward / num_intersections
        current_epsilon = agent.epsilon
        avg_loss = np.mean(episode_losses) if episode_losses else 0
        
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
            if episode_losses:
                print(f"         Avg Loss: {avg_loss:.4f} | Buffer Size: {len(agent.replay_buffer)}")
    
    # Save model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/shared_policy.pth'
    agent.save(model_path)
    print(f"\nModel saved to: {model_path}")
    
    # Save results
    logger.save()
    
    print("\n" + "="*70)
    print("EXPERIMENT COMPLETED")
    print("="*70)
    print(f"Final epsilon: {agent.epsilon:.4f}")
    print(f"Replay buffer size: {len(agent.replay_buffer)}")
    
    return logger.get_metrics()


if __name__ == "__main__":
    metrics = run_shared_policy(
        num_episodes=500,
        num_intersections=3,
        max_steps=500,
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
    
    print("\nShared policy neural MARL experiment completed successfully!")
    
    # Generate plots
    print("\nGenerating plots...")
    import os
    os.makedirs('plots', exist_ok=True)
    
    plot_learning_curve(
        {'Shared Policy': metrics},
        save_path='plots/shared_policy_reward.png',
        title='Shared Policy Neural MARL: Reward vs Episode'
    )
    
    plot_queue_metrics(
        {'Shared Policy': metrics},
        save_path='plots/shared_policy_queues.png',
        title='Shared Policy Neural MARL: Queue Metrics'
    )
    
    print("Plots saved to plots/ directory")




