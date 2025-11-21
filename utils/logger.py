"""
Logger Utility
==============

Simple logging utility for tracking training progress and metrics.
"""

import json
import os
from datetime import datetime


class Logger:
    """
    Simple logger for tracking training metrics.
    """
    
    def __init__(self, log_dir='logs', experiment_name='experiment'):
        """
        Initialize logger.
        
        Args:
            log_dir (str): Directory to save logs
            experiment_name (str): Name of experiment
        """
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        self.metrics = {
            'episode': [],
            'total_reward': [],
            'avg_reward': [],
            'total_vehicles': [],
            'avg_queue_length': [],
            'max_queue_length': [],
            'epsilon': []
        }
        
        # Create log directory if it doesn't exist
        os.makedirs(log_dir, exist_ok=True)
        
        # Generate unique log file name with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_file = os.path.join(log_dir, f'{experiment_name}_{timestamp}.json')
    
    def log_episode(self, episode, total_reward, avg_reward, 
                   total_vehicles, avg_queue, max_queue, epsilon=None):
        """
        Log metrics for an episode.
        
        Args:
            episode (int): Episode number
            total_reward (float): Total reward sum
            avg_reward (float): Average reward per agent
            total_vehicles (float): Total vehicles in system
            avg_queue (float): Average queue length
            max_queue (float): Maximum queue length
            epsilon (float): Current exploration rate
        """
        self.metrics['episode'].append(episode)
        self.metrics['total_reward'].append(float(total_reward))
        self.metrics['avg_reward'].append(float(avg_reward))
        self.metrics['total_vehicles'].append(float(total_vehicles))
        self.metrics['avg_queue_length'].append(float(avg_queue))
        self.metrics['max_queue_length'].append(float(max_queue))
        self.metrics['epsilon'].append(float(epsilon) if epsilon is not None else None)
    
    def print_episode(self, episode, total_reward, avg_reward, 
                     total_vehicles, avg_queue, max_queue, epsilon=None):
        """
        Print episode metrics to console.
        
        Args:
            episode (int): Episode number
            total_reward (float): Total reward sum
            avg_reward (float): Average reward per agent
            total_vehicles (float): Total vehicles
            avg_queue (float): Average queue length
            max_queue (float): Maximum queue length
            epsilon (float): Exploration rate
        """
        print(f"Episode {episode:4d} | "
              f"Total Reward: {total_reward:8.2f} | "
              f"Avg Reward: {avg_reward:7.2f} | "
              f"Total Vehicles: {total_vehicles:6.1f} | "
              f"Avg Queue: {avg_queue:5.2f} | "
              f"Max Queue: {max_queue:5.1f}", end='')
        
        if epsilon is not None:
            print(f" | Epsilon: {epsilon:.3f}")
        else:
            print()
    
    def save(self):
        """Save metrics to JSON file."""
        with open(self.log_file, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        print(f"\nMetrics saved to: {self.log_file}")
    
    def get_metrics(self):
        """Get all logged metrics."""
        return self.metrics
    
    def load(self, filepath):
        """
        Load metrics from file.
        
        Args:
            filepath (str): Path to metrics file
        """
        with open(filepath, 'r') as f:
            self.metrics = json.load(f)


class ConsoleLogger:
    """
    Simple console logger for quick experiments.
    """
    
    @staticmethod
    def log_info(message):
        """Log info message."""
        print(f"[INFO] {message}")
    
    @staticmethod
    def log_warning(message):
        """Log warning message."""
        print(f"[WARNING] {message}")
    
    @staticmethod
    def log_error(message):
        """Log error message."""
        print(f"[ERROR] {message}")
    
    @staticmethod
    def log_success(message):
        """Log success message."""
        print(f"[SUCCESS] {message}")




