"""
Traffic Environment Module
===========================

This module provides a Gym-like interface for the multi-agent traffic control environment.
"""

import numpy as np
from env.corridor import TrafficCorridor


class TrafficEnv:
    """
    Multi-agent traffic signal control environment with Gym-like interface.
    
    This environment supports:
    - Independent learning (each agent sees only local state)
    - Cooperative learning (agents can access neighbor information)
    - Shared policy learning (symmetric state representation)
    """
    
    def __init__(self,
                 num_intersections=3,
                 min_green_time=5,
                 max_queue_capacity=50,
                 arrival_rates=None,
                 departure_rate=0.3,
                 max_steps=500):
        """
        Initialize traffic environment.
        
        Args:
            num_intersections (int): Number of intersections
            min_green_time (int): Minimum green time constraint
            max_queue_capacity (int): Maximum queue capacity
            arrival_rates (list): Arrival rates for each intersection
            departure_rate (float): Departure rate
            max_steps (int): Maximum steps per episode
        """
        self.num_intersections = num_intersections
        self.max_steps = max_steps
        self.current_step = 0
        
        # Create corridor
        self.corridor = TrafficCorridor(
            num_intersections=num_intersections,
            min_green_time=min_green_time,
            max_queue_capacity=max_queue_capacity,
            arrival_rates=arrival_rates,
            departure_rate=departure_rate
        )
        
        # Action and observation space dimensions
        self.action_dim = 2  # [keep, switch]
        self.state_dim = 5  # [q_N, q_S, q_E, q_W, phase]
    
    def reset(self):
        """
        Reset environment to initial state.
        
        Returns:
            dict: Dictionary containing:
                - 'states': List of states for each agent
                - 'cooperative_states': List of states with neighbor info
        """
        self.corridor.reset()
        self.current_step = 0
        
        states = self.corridor.get_states(include_phase=True)
        cooperative_states = [
            self.corridor.get_cooperative_state(i) 
            for i in range(self.num_intersections)
        ]
        
        return {
            'states': states,
            'cooperative_states': cooperative_states
        }
    
    def step(self, actions):
        """
        Execute one environment step.
        
        Args:
            actions (list): List of actions for each intersection
        
        Returns:
            tuple: (next_states_dict, rewards, done, info)
                - next_states_dict: Dictionary with 'states' and 'cooperative_states'
                - rewards: List of rewards for each agent
                - done: Boolean indicating episode termination
                - info: Dictionary with additional information
        """
        # Apply actions
        self.corridor.apply_actions(actions)
        
        # Update environment dynamics
        self.corridor.step()
        
        # Compute rewards
        rewards = self.corridor.compute_rewards()
        
        # Get next states
        next_states = self.corridor.get_states(include_phase=True)
        next_cooperative_states = [
            self.corridor.get_cooperative_state(i) 
            for i in range(self.num_intersections)
        ]
        
        # Check termination
        self.current_step += 1
        done = self.current_step >= self.max_steps
        
        # Gather info
        info = {
            'step': self.current_step,
            'statistics': self.corridor.get_statistics()
        }
        
        next_states_dict = {
            'states': next_states,
            'cooperative_states': next_cooperative_states
        }
        
        return next_states_dict, rewards, done, info
    
    def render(self, mode='human'):
        """
        Render current environment state.
        
        Args:
            mode (str): Rendering mode
        """
        if mode == 'human':
            print(f"\n{'='*60}")
            print(f"Step: {self.current_step}/{self.max_steps}")
            print(f"{'='*60}")
            
            for i, intersection in enumerate(self.corridor.intersections):
                phase_name = "NS-Green" if intersection.current_phase == 0 else "EW-Green"
                print(f"\nIntersection {i}:")
                print(f"  Phase: {phase_name} (time in phase: {intersection.time_since_phase_change})")
                print(f"  Queues: N={intersection.queues[0]:.1f}, "
                      f"S={intersection.queues[1]:.1f}, "
                      f"E={intersection.queues[2]:.1f}, "
                      f"W={intersection.queues[3]:.1f}")
                print(f"  Total: {intersection.get_total_queue_length():.1f}")
            
            stats = self.corridor.get_statistics()
            print(f"\nCorridor Statistics:")
            print(f"  Total Vehicles: {stats['total_vehicles']:.1f}")
            print(f"  Avg Queue Length: {stats['avg_queue_length']:.2f}")
            print(f"  Max Queue Length: {stats['max_queue_length']:.1f}")
            print(f"{'='*60}\n")
    
    def get_state_dim(self, cooperative=False):
        """
        Get state dimension.
        
        Args:
            cooperative (bool): Whether using cooperative state
        
        Returns:
            int: State dimension
        """
        if cooperative:
            # Local state + neighbor queue info (max 2 neighbors)
            return self.state_dim + 2
        else:
            return self.state_dim
    
    def get_action_dim(self):
        """Get action dimension."""
        return self.action_dim
    
    def sample_action(self):
        """Sample random action for all agents."""
        return [np.random.randint(0, 2) for _ in range(self.num_intersections)]


def make_env(num_intersections=3, max_steps=500):
    """
    Factory function to create a traffic environment.
    
    Args:
        num_intersections (int): Number of intersections
        max_steps (int): Maximum steps per episode
    
    Returns:
        TrafficEnv: Initialized environment
    """
    return TrafficEnv(
        num_intersections=num_intersections,
        max_steps=max_steps
    )




