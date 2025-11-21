"""
Independent Q-Learning Agent
=============================

This module implements a tabular Q-learning agent for traffic signal control.
Each agent learns independently without considering other agents.
"""

import numpy as np
from collections import defaultdict


class QLearningAgent:
    """
    Tabular Q-learning agent with epsilon-greedy exploration.
    
    Attributes:
        agent_id (int): Unique identifier for this agent
        state_dim (int): Dimension of state space
        action_dim (int): Dimension of action space
        learning_rate (float): Learning rate (alpha)
        discount_factor (float): Discount factor (gamma)
        epsilon (float): Exploration rate
        epsilon_decay (float): Decay rate for epsilon
        epsilon_min (float): Minimum epsilon value
        q_table (defaultdict): Q-value table
    """
    
    def __init__(self,
                 agent_id=0,
                 state_dim=5,
                 action_dim=2,
                 learning_rate=0.1,
                 discount_factor=0.95,
                 epsilon=1.0,
                 epsilon_decay=0.995,
                 epsilon_min=0.01):
        """
        Initialize Q-learning agent.
        
        Args:
            agent_id (int): Agent identifier
            state_dim (int): State space dimension
            action_dim (int): Action space dimension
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
        
        # Q-table: defaultdict returns 0 for unseen state-action pairs
        self.q_table = defaultdict(lambda: np.zeros(action_dim))
    
    def discretize_state(self, state):
        """
        Discretize continuous state into discrete bins.
        
        Args:
            state (np.ndarray): Continuous state vector
        
        Returns:
            tuple: Discretized state (hashable)
        """
        # Discretize queue lengths into bins of size 5
        discretized = []
        for i in range(len(state)):
            if i < 4:  # Queue lengths
                discretized.append(int(state[i] // 5))
            else:  # Phase (already discrete)
                discretized.append(int(state[i]))
        return tuple(discretized)
    
    def select_action(self, state, training=True):
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state (np.ndarray): Current state
            training (bool): Whether in training mode
        
        Returns:
            int: Selected action
        """
        state_key = self.discretize_state(state)
        
        if training and np.random.random() < self.epsilon:
            # Explore: random action
            return np.random.randint(0, self.action_dim)
        else:
            # Exploit: best action
            q_values = self.q_table[state_key]
            return np.argmax(q_values)
    
    def update(self, state, action, reward, next_state, done):
        """
        Update Q-table using Q-learning update rule.
        
        Args:
            state (np.ndarray): Current state
            action (int): Action taken
            reward (float): Reward received
            next_state (np.ndarray): Next state
            done (bool): Whether episode is done
        """
        state_key = self.discretize_state(state)
        next_state_key = self.discretize_state(next_state)
        
        # Current Q-value
        current_q = self.q_table[state_key][action]
        
        # Best next Q-value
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
    
    def save(self, filepath):
        """
        Save Q-table to file.
        
        Args:
            filepath (str): Path to save Q-table
        """
        np.save(filepath, dict(self.q_table))
    
    def load(self, filepath):
        """
        Load Q-table from file.
        
        Args:
            filepath (str): Path to load Q-table from
        """
        loaded_dict = np.load(filepath, allow_pickle=True).item()
        self.q_table = defaultdict(lambda: np.zeros(self.action_dim), loaded_dict)
    
    def __repr__(self):
        """String representation of agent."""
        return (f"QLearningAgent(id={self.agent_id}, "
                f"epsilon={self.epsilon:.3f}, "
                f"q_table_size={len(self.q_table)})")


class MultiAgentQLearning:
    """
    Manager for multiple independent Q-learning agents.
    """
    
    def __init__(self,
                 num_agents=3,
                 state_dim=5,
                 action_dim=2,
                 learning_rate=0.1,
                 discount_factor=0.95,
                 epsilon=1.0,
                 epsilon_decay=0.995,
                 epsilon_min=0.01):
        """
        Initialize multi-agent Q-learning system.
        
        Args:
            num_agents (int): Number of agents
            state_dim (int): State dimension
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
            agent = QLearningAgent(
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
    
    def select_actions(self, states, training=True):
        """
        Select actions for all agents.
        
        Args:
            states (list): List of states for each agent
            training (bool): Whether in training mode
        
        Returns:
            list: List of actions for each agent
        """
        actions = []
        for i, agent in enumerate(self.agents):
            action = agent.select_action(states[i], training)
            actions.append(action)
        return actions
    
    def update(self, states, actions, rewards, next_states, done):
        """
        Update all agents.
        
        Args:
            states (list): List of states
            actions (list): List of actions
            rewards (list): List of rewards
            next_states (list): List of next states
            done (bool): Episode done flag
        """
        for i, agent in enumerate(self.agents):
            agent.update(states[i], actions[i], rewards[i], next_states[i], done)
    
    def decay_epsilon(self):
        """Decay epsilon for all agents."""
        for agent in self.agents:
            agent.decay_epsilon()




