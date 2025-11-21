"""
Intersection Module
===================

This module implements a single traffic intersection with 4-way junction logic.
Each intersection manages:
- Vehicle queues in 4 directions (N, S, E, W)
- Signal phase (NS-Green or EW-Green)
- Minimum green time constraint
- Vehicle arrival and departure dynamics
"""

import numpy as np


class Intersection:
    """
    Represents a single 4-way traffic intersection.
    
    Attributes:
        intersection_id (int): Unique identifier for this intersection
        queues (np.ndarray): Vehicle queue lengths [N, S, E, W]
        current_phase (int): Current signal phase (0=NS-Green, 1=EW-Green)
        time_since_phase_change (int): Steps since last phase switch
        min_green_time (int): Minimum time a phase must remain active
        max_queue_capacity (int): Maximum vehicles per queue
        arrival_rates (np.ndarray): Arrival probability per direction
        departure_rate (float): Probability of vehicle leaving when green
    """
    
    def __init__(self, 
                 intersection_id=0, 
                 min_green_time=5, 
                 max_queue_capacity=50,
                 arrival_rates=None,
                 departure_rate=0.3):
        """
        Initialize a traffic intersection.
        
        Args:
            intersection_id (int): Unique ID for this intersection
            min_green_time (int): Minimum steps before phase can switch
            max_queue_capacity (int): Maximum vehicles per queue
            arrival_rates (np.ndarray): Arrival probability [N, S, E, W]
            departure_rate (float): Departure probability when green
        """
        self.intersection_id = intersection_id
        self.min_green_time = min_green_time
        self.max_queue_capacity = max_queue_capacity
        self.departure_rate = departure_rate
        
        # Initialize queues (N, S, E, W)
        self.queues = np.zeros(4, dtype=np.float32)
        
        # Initialize signal phase (0 = NS-Green, 1 = EW-Green)
        self.current_phase = 0
        self.time_since_phase_change = 0
        
        # Default arrival rates (uniform across directions)
        if arrival_rates is None:
            self.arrival_rates = np.array([0.2, 0.2, 0.2, 0.2])
        else:
            self.arrival_rates = np.array(arrival_rates)
    
    def reset(self):
        """Reset intersection to initial state."""
        self.queues = np.zeros(4, dtype=np.float32)
        self.current_phase = 0
        self.time_since_phase_change = 0
    
    def get_state(self, include_phase=True):
        """
        Get current state representation.
        
        Args:
            include_phase (bool): Whether to include current phase in state
        
        Returns:
            np.ndarray: State vector [queues, phase] or just [queues]
        """
        if include_phase:
            return np.concatenate([self.queues, [self.current_phase]])
        else:
            return self.queues.copy()
    
    def get_total_queue_length(self):
        """Get total number of vehicles waiting."""
        return np.sum(self.queues)
    
    def can_switch_phase(self):
        """Check if phase can be switched (respects minimum green time)."""
        return self.time_since_phase_change >= self.min_green_time
    
    def apply_action(self, action):
        """
        Apply action to intersection.
        
        Args:
            action (int): 0 = keep phase, 1 = switch phase
        
        Returns:
            bool: True if phase was switched, False otherwise
        """
        switched = False
        
        if action == 1 and self.can_switch_phase():
            # Switch phase
            self.current_phase = 1 - self.current_phase
            self.time_since_phase_change = 0
            switched = True
        else:
            # Keep current phase
            self.time_since_phase_change += 1
        
        return switched
    
    def step(self):
        """
        Simulate one time step of intersection dynamics.
        
        Process:
        1. Vehicle arrivals (stochastic)
        2. Vehicle departures (green directions only)
        3. Update queue lengths
        """
        # Vehicle arrivals (Bernoulli process)
        arrivals = np.random.binomial(1, self.arrival_rates)
        self.queues += arrivals
        
        # Vehicle departures (only for green directions)
        if self.current_phase == 0:
            # NS-Green: North and South can depart
            green_directions = [0, 1]
        else:
            # EW-Green: East and West can depart
            green_directions = [2, 3]
        
        for direction in green_directions:
            if self.queues[direction] > 0:
                # Stochastic departure
                departures = np.random.binomial(
                    int(self.queues[direction]), 
                    self.departure_rate
                )
                self.queues[direction] -= departures
        
        # Clip queues to capacity
        self.queues = np.clip(self.queues, 0, self.max_queue_capacity)
    
    def compute_reward(self):
        """
        Compute reward for current state.
        
        Returns:
            float: Negative sum of queue lengths (encourages minimizing congestion)
        """
        return -np.sum(self.queues)
    
    def __repr__(self):
        """String representation of intersection state."""
        return (f"Intersection {self.intersection_id}: "
                f"Queues={self.queues}, "
                f"Phase={self.current_phase}, "
                f"TimeInPhase={self.time_since_phase_change}")




