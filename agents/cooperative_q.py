"""
Cooperative Q-Learning Agent
==============================

This module implements cooperative Q-learning agents that share neighbor information.
Each agent's state includes congestion information from neighboring intersections.
"""

import numpy as np
from collections import defaultdict


class CooperativeQLearningAgent:
    """
    Cooperative Q-learning agent that considers neighbor information.
    
    This agent extends standard Q-learning by including neighbor queue information
    in the state representation, enabling coordination between adjacent intersections.
    """
    
    def __init__(self,
                 agent_id=0,
                 state_dim=7,  # 5 local + up to 2 neighbor queues
                 action_dim=2,
                 learning_rate=0.1,
                 discount_factor=0.95,
                 epsilon=1.0,
                 epsilon_decay=0.995,
                 epsilon_min=0.01):
        """
        Initialize cooperative Q-learning agent.
        
        Args:
            agent_id (int): Agent identifier
            state_dim (int): State dimension (includes neighbor info)
            action_dim (int): Action dimension
            learning_rate (float): Learning rate
            discount_factor (float): Discount factor
            epsilon (float): Initial exploration rate
            epsilon_decay (float): Epsilon decay rate
            epsilon_min (float): Minimum epsilon
        """
        self.agent_id = agent_id
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Q-table with default zero values
        self.q_table = defaultdict(lambda: np.zeros(action_dim))
    
    def discretize_state(self, state):
        """
        Discretize cooperative state (including neighbor info).
        
        Args:
            state (np.ndarray): State vector [local_queues, phase, neighbor_queues]
        
        Returns:
            tuple: Discretized state
        """
        discretized = []
        
        # Discretize all features with appropriate bin sizes
        for i in range(len(state)):
            if i < 4:  # Local queue lengths
                discretized.append(int(state[i] // 5))
            elif i == 4:  # Phase (binary)
                discretized.append(int(state[i]))
            else:  # Neighbor total queues
                discretized.append(int(state[i] // 10))  # Coarser bins for totals
        
        return tuple(discretized)
    
    def select_action(self, state, training=True):
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state (np.ndarray): Current cooperative state
            training (bool): Whether in training mode
        
        Returns:
            int: Selected action
        """
        state_key = self.discretize_state(state)
        
        if training and np.random.random() < self.epsilon:
            # Explore
            return np.random.randint(0, self.action_dim)
        else:
            # Exploit
            q_values = self.q_table[state_key]
            return np.argmax(q_values)
    
    def update(self, state, action, reward, next_state, done):
        """
        Update Q-table using Q-learning rule.
        
        Args:
            state (np.ndarray): Current state
            action (int): Action taken
            reward (float): Reward received
            next_state (np.ndarray): Next state
            done (bool): Episode done flag
        """
        state_key = self.discretize_state(state)
        next_state_key = self.discretize_state(next_state)
        
        current_q = self.q_table[state_key][action]
        
        if done:
            next_max_q = 0
        else:
            next_max_q = np.max(self.q_table[next_state_key])
        
        # Q-learning update
        td_target = reward + self.discount_factor * next_max_q
        td_error = td_target - current_q
        self.q_table[state_key][action] += self.learning_rate * td_error
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def __repr__(self):
        """String representation."""
        return (f"CooperativeQLearningAgent(id={self.agent_id}, "
                f"epsilon={self.epsilon:.3f}, "
                f"q_table_size={len(self.q_table)})")


class MultiAgentCooperativeQLearning:
    """
    Manager for multiple cooperative Q-learning agents.
    """
    
    def __init__(self,
                 num_agents=3,
                 state_dim=7,
                 action_dim=2,
                 learning_rate=0.1,
                 discount_factor=0.95,
                 epsilon=1.0,
                 epsilon_decay=0.995,
                 epsilon_min=0.01):
        """
        Initialize multi-agent cooperative Q-learning.
        
        Args:
            num_agents (int): Number of agents
            state_dim (int): Cooperative state dimension
            action_dim (int): Action dimension
            learning_rate (float): Learning rate
            discount_factor (float): Discount factor
            epsilon (float): Initial exploration rate
            epsilon_decay (float): Epsilon decay rate
            epsilon_min (float): Minimum epsilon
        """
        self.num_agents = num_agents
        self.agents = []
        
        for i in range(num_agents):
            agent = CooperativeQLearningAgent(
                agent_id=i,
                state_dim=state_dim,
                action_dim=action_dim,
                learning_rate=learning_rate,
                discount_factor=discount_factor,
                epsilon=epsilon,
                epsilon_decay=epsilon_decay,
                epsilon_min=epsilon_min
            )
            self.agents.append(agent)
    
    def select_actions(self, cooperative_states, training=True):
        """
        Select actions for all agents using cooperative states.
        
        Args:
            cooperative_states (list): List of cooperative states
            training (bool): Training mode flag
        
        Returns:
            list: Actions for each agent
        """
        actions = []
        for i, agent in enumerate(self.agents):
            action = agent.select_action(cooperative_states[i], training)
            actions.append(action)
        return actions
    
    def update(self, states, actions, rewards, next_states, done):
        """
        Update all agents.
        
        Args:
            states (list): Current cooperative states
            actions (list): Actions taken
            rewards (list): Rewards received
            next_states (list): Next cooperative states
            done (bool): Episode done flag
        """
        for i, agent in enumerate(self.agents):
            agent.update(states[i], actions[i], rewards[i], next_states[i], done)
    
    def decay_epsilon(self):
        """Decay epsilon for all agents."""
        for agent in self.agents:
            agent.decay_epsilon()




