"""
Traffic Corridor Module
========================

This module manages multiple intersections in a traffic corridor.
It handles:
- Multi-intersection coordination
- Neighbor connectivity
- Information sharing between intersections
"""

import numpy as np
from env.intersection import Intersection


class TrafficCorridor:
    """
    Manages a corridor of multiple intersections.
    
    Attributes:
        num_intersections (int): Number of intersections in corridor
        intersections (list): List of Intersection objects
        neighbor_graph (dict): Adjacency information for each intersection
    """
    
    def __init__(self, 
                 num_intersections=3,
                 min_green_time=5,
                 max_queue_capacity=50,
                 arrival_rates=None,
                 departure_rate=0.3):
        """
        Initialize a traffic corridor.
        
        Args:
            num_intersections (int): Number of intersections
            min_green_time (int): Minimum green time for all intersections
            max_queue_capacity (int): Maximum queue capacity
            arrival_rates (list): List of arrival rate arrays for each intersection
            departure_rate (float): Departure rate for all intersections
        """
        self.num_intersections = num_intersections
        self.intersections = []
        
        # Create intersections
        for i in range(num_intersections):
            rates = arrival_rates[i] if arrival_rates else None
            intersection = Intersection(
                intersection_id=i,
                min_green_time=min_green_time,
                max_queue_capacity=max_queue_capacity,
                arrival_rates=rates,
                departure_rate=departure_rate
            )
            self.intersections.append(intersection)
        
        # Build neighbor graph (linear corridor: each connected to adjacent)
        self.neighbor_graph = self._build_neighbor_graph()
    
    def _build_neighbor_graph(self):
        """
        Build adjacency graph for corridor.
        
        Returns:
            dict: Mapping of intersection_id -> list of neighbor ids
        """
        graph = {}
        for i in range(self.num_intersections):
            neighbors = []
            if i > 0:
                neighbors.append(i - 1)  # Left neighbor
            if i < self.num_intersections - 1:
                neighbors.append(i + 1)  # Right neighbor
            graph[i] = neighbors
        return graph
    
    def reset(self):
        """Reset all intersections."""
        for intersection in self.intersections:
            intersection.reset()
    
    def get_states(self, include_phase=True):
        """
        Get states for all intersections.
        
        Args:
            include_phase (bool): Include phase in state
        
        Returns:
            list: List of state arrays for each intersection
        """
        return [intersection.get_state(include_phase) 
                for intersection in self.intersections]
    
    def get_neighbor_info(self, intersection_id):
        """
        Get neighbor queue information for an intersection.
        
        Args:
            intersection_id (int): ID of intersection
        
        Returns:
            np.ndarray: Array of neighbor total queue lengths
        """
        neighbor_ids = self.neighbor_graph[intersection_id]
        neighbor_queues = []
        
        for neighbor_id in neighbor_ids:
            total_queue = self.intersections[neighbor_id].get_total_queue_length()
            neighbor_queues.append(total_queue)
        
        return np.array(neighbor_queues, dtype=np.float32)
    
    def get_cooperative_state(self, intersection_id):
        """
        Get state including neighbor information.
        
        Args:
            intersection_id (int): ID of intersection
        
        Returns:
            np.ndarray: Combined state [local_state, neighbor_info]
        """
        local_state = self.intersections[intersection_id].get_state()
        neighbor_info = self.get_neighbor_info(intersection_id)
        return np.concatenate([local_state, neighbor_info])
    
    def apply_actions(self, actions):
        """
        Apply actions to all intersections.
        
        Args:
            actions (list): List of actions for each intersection
        
        Returns:
            list: List of bools indicating if phase was switched
        """
        switches = []
        for i, action in enumerate(actions):
            switched = self.intersections[i].apply_action(action)
            switches.append(switched)
        return switches
    
    def step(self):
        """Simulate one time step for all intersections."""
        for intersection in self.intersections:
            intersection.step()
    
    def compute_rewards(self):
        """
        Compute rewards for all intersections.
        
        Returns:
            list: List of rewards for each intersection
        """
        return [intersection.compute_reward() 
                for intersection in self.intersections]
    
    def get_total_vehicles(self):
        """Get total vehicles across all intersections."""
        return sum(intersection.get_total_queue_length() 
                  for intersection in self.intersections)
    
    def get_statistics(self):
        """
        Get corridor statistics.
        
        Returns:
            dict: Statistics including total vehicles, avg queue, max queue
        """
        all_queues = np.concatenate([i.queues for i in self.intersections])
        return {
            'total_vehicles': self.get_total_vehicles(),
            'avg_queue_length': np.mean(all_queues),
            'max_queue_length': np.max(all_queues),
            'min_queue_length': np.min(all_queues)
        }
    
    def __repr__(self):
        """String representation of corridor."""
        return f"TrafficCorridor with {self.num_intersections} intersections"




