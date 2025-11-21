"""
Plotting Utilities
==================

Utilities for visualizing training results and performance metrics.
"""

import matplotlib.pyplot as plt
import numpy as np
import os


def plot_learning_curve(metrics_dict, save_path='reward_curve.png', 
                       title='Learning Curves', show=False):
    """
    Plot learning curves comparing different methods.
    
    Args:
        metrics_dict (dict): Dictionary mapping method_name -> metrics
        save_path (str): Path to save figure
        title (str): Plot title
        show (bool): Whether to display plot
    """
    plt.figure(figsize=(12, 6))
    
    for method_name, metrics in metrics_dict.items():
        episodes = metrics.get('episode', [])
        total_rewards = metrics.get('total_reward', [])
        
        if len(episodes) > 0 and len(total_rewards) > 0:
            # Smooth curve with moving average
            window = min(20, len(total_rewards) // 10 + 1)
            if len(total_rewards) >= window:
                smoothed = moving_average(total_rewards, window)
                plt.plot(episodes[:len(smoothed)], smoothed, 
                        label=method_name, linewidth=2)
            else:
                plt.plot(episodes, total_rewards, label=method_name, linewidth=2)
    
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Total Reward', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Learning curve saved to: {save_path}")
    
    if show:
        plt.show()
    plt.close()


def plot_queue_metrics(metrics_dict, save_path='queue_metrics.png',
                      title='Queue Length Metrics', show=False):
    """
    Plot queue length metrics over episodes.
    
    Args:
        metrics_dict (dict): Dictionary mapping method_name -> metrics
        save_path (str): Path to save figure
        title (str): Plot title
        show (bool): Whether to display plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Average Queue Length
    for method_name, metrics in metrics_dict.items():
        episodes = metrics.get('episode', [])
        avg_queues = metrics.get('avg_queue_length', [])
        
        if len(episodes) > 0 and len(avg_queues) > 0:
            window = min(20, len(avg_queues) // 10 + 1)
            if len(avg_queues) >= window:
                smoothed = moving_average(avg_queues, window)
                axes[0].plot(episodes[:len(smoothed)], smoothed,
                           label=method_name, linewidth=2)
            else:
                axes[0].plot(episodes, avg_queues, label=method_name, linewidth=2)
    
    axes[0].set_xlabel('Episode', fontsize=11)
    axes[0].set_ylabel('Average Queue Length', fontsize=11)
    axes[0].set_title('Average Queue Length Over Time', fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Maximum Queue Length
    for method_name, metrics in metrics_dict.items():
        episodes = metrics.get('episode', [])
        max_queues = metrics.get('max_queue_length', [])
        
        if len(episodes) > 0 and len(max_queues) > 0:
            window = min(20, len(max_queues) // 10 + 1)
            if len(max_queues) >= window:
                smoothed = moving_average(max_queues, window)
                axes[1].plot(episodes[:len(smoothed)], smoothed,
                           label=method_name, linewidth=2)
            else:
                axes[1].plot(episodes, max_queues, label=method_name, linewidth=2)
    
    axes[1].set_xlabel('Episode', fontsize=11)
    axes[1].set_ylabel('Maximum Queue Length', fontsize=11)
    axes[1].set_title('Maximum Queue Length Over Time', fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Queue metrics plot saved to: {save_path}")
    
    if show:
        plt.show()
    plt.close()


def plot_epsilon_decay(metrics, save_path='epsilon_decay.png', show=False):
    """
    Plot epsilon decay over episodes.
    
    Args:
        metrics (dict): Metrics dictionary
        save_path (str): Path to save figure
        show (bool): Whether to display plot
    """
    episodes = metrics.get('episode', [])
    epsilons = metrics.get('epsilon', [])
    
    if len(episodes) == 0 or len(epsilons) == 0:
        print("No epsilon data to plot")
        return
    
    # Filter out None values
    valid_data = [(e, eps) for e, eps in zip(episodes, epsilons) if eps is not None]
    if len(valid_data) == 0:
        print("No valid epsilon data to plot")
        return
    
    episodes, epsilons = zip(*valid_data)
    
    plt.figure(figsize=(10, 5))
    plt.plot(episodes, epsilons, linewidth=2, color='blue')
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Epsilon (Exploration Rate)', fontsize=12)
    plt.title('Exploration Rate Decay', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Epsilon decay plot saved to: {save_path}")
    
    if show:
        plt.show()
    plt.close()


def plot_comparison_bar(metrics_dict, save_path='comparison.png', show=False):
    """
    Create bar plot comparing final performance of different methods.
    
    Args:
        metrics_dict (dict): Dictionary mapping method_name -> metrics
        save_path (str): Path to save figure
        show (bool): Whether to display plot
    """
    methods = []
    final_rewards = []
    final_avg_queues = []
    
    for method_name, metrics in metrics_dict.items():
        if len(metrics.get('total_reward', [])) > 0:
            methods.append(method_name)
            # Average over last 50 episodes
            rewards = metrics['total_reward'][-50:]
            final_rewards.append(np.mean(rewards))
            
            queues = metrics['avg_queue_length'][-50:]
            final_avg_queues.append(np.mean(queues))
    
    if len(methods) == 0:
        print("No data to plot")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Average Total Reward (last 50 episodes)
    x_pos = np.arange(len(methods))
    axes[0].bar(x_pos, final_rewards, color='steelblue', alpha=0.8)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(methods, rotation=15, ha='right')
    axes[0].set_ylabel('Average Total Reward', fontsize=11)
    axes[0].set_title('Final Performance (Avg of Last 50 Episodes)', 
                     fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Average Queue Length (last 50 episodes)
    axes[1].bar(x_pos, final_avg_queues, color='coral', alpha=0.8)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(methods, rotation=15, ha='right')
    axes[1].set_ylabel('Average Queue Length', fontsize=11)
    axes[1].set_title('Final Queue Performance (Avg of Last 50 Episodes)',
                     fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Comparison plot saved to: {save_path}")
    
    if show:
        plt.show()
    plt.close()


def moving_average(data, window_size):
    """
    Compute moving average for smoothing curves.
    
    Args:
        data (list): Data to smooth
        window_size (int): Window size for averaging
    
    Returns:
        np.ndarray: Smoothed data
    """
    if len(data) < window_size:
        return np.array(data)
    
    weights = np.ones(window_size) / window_size
    return np.convolve(data, weights, mode='valid')


def create_summary_plots(metrics_dict, output_dir='plots'):
    """
    Create all summary plots for an experiment.
    
    Args:
        metrics_dict (dict): Dictionary mapping method_name -> metrics
        output_dir (str): Directory to save plots
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\nGenerating summary plots...")
    
    # Learning curves
    plot_learning_curve(
        metrics_dict,
        save_path=os.path.join(output_dir, 'reward_curve.png'),
        title='Learning Curves: Reward vs Episode'
    )
    
    # Queue metrics
    plot_queue_metrics(
        metrics_dict,
        save_path=os.path.join(output_dir, 'queue_metrics.png'),
        title='Queue Length Metrics'
    )
    
    # Comparison bar chart
    plot_comparison_bar(
        metrics_dict,
        save_path=os.path.join(output_dir, 'comparison.png')
    )
    
    print(f"\nAll plots saved to: {output_dir}/")




