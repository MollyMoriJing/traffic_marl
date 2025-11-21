"""
Shared Policy Neural MARL Agent
=================================

This module implements a shared neural network policy for all agents.
Exploits structural symmetry: all intersections use the same network.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random


class PolicyNetwork(nn.Module):
    """
    Feedforward neural network for shared policy.
    
    Architecture:
        Input -> Hidden(64) -> ReLU -> Hidden(64) -> ReLU -> Output(actions)
    """
    
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        """
        Initialize policy network.
        
        Args:
            state_dim (int): State dimension
            action_dim (int): Action dimension
            hidden_dim (int): Hidden layer dimension
        """
        super(PolicyNetwork, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, x):
        """Forward pass."""
        return self.network(x)


class ReplayBuffer:
    """
    Experience replay buffer for training stability.
    """
    
    def __init__(self, capacity=10000):
        """
        Initialize replay buffer.
        
        Args:
            capacity (int): Maximum buffer size
        """
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """Add experience to buffer."""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """Sample random batch of experiences."""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        """Get buffer size."""
        return len(self.buffer)


class SharedPolicyAgent:
    """
    Shared policy agent using neural network with experience replay.
    
    All agents share the same network parameters, exploiting symmetry.
    Uses DQN-style learning with target network.
    """
    
    def __init__(self,
                 state_dim=5,
                 action_dim=2,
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
        Initialize shared policy agent.
        
        Args:
            state_dim (int): State dimension
            action_dim (int): Action dimension
            hidden_dim (int): Hidden layer size
            learning_rate (float): Learning rate
            discount_factor (float): Discount factor
            epsilon (float): Initial exploration rate
            epsilon_decay (float): Epsilon decay
            epsilon_min (float): Minimum epsilon
            buffer_capacity (int): Replay buffer size
            batch_size (int): Training batch size
            target_update_freq (int): Target network update frequency
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.update_counter = 0
        
        # Networks
        self.policy_net = PolicyNetwork(state_dim, action_dim, hidden_dim)
        self.target_net = PolicyNetwork(state_dim, action_dim, hidden_dim)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_capacity)
    
    def select_action(self, state, training=True):
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state (np.ndarray): Current state
            training (bool): Training mode flag
        
        Returns:
            int: Selected action
        """
        if training and np.random.random() < self.epsilon:
            # Explore
            return np.random.randint(0, self.action_dim)
        else:
            # Exploit
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                q_values = self.policy_net(state_tensor)
                return q_values.argmax().item()
    
    def select_actions_batch(self, states, training=True):
        """
        Select actions for multiple agents (batch processing).
        
        Args:
            states (list): List of states
            training (bool): Training mode flag
        
        Returns:
            list: Actions for each agent
        """
        actions = []
        for state in states:
            action = self.select_action(state, training)
            actions.append(action)
        return actions
    
    def store_transition(self, state, action, reward, next_state, done):
        """
        Store transition in replay buffer.
        
        Args:
            state (np.ndarray): Current state
            action (int): Action taken
            reward (float): Reward received
            next_state (np.ndarray): Next state
            done (bool): Done flag
        """
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def store_transitions_batch(self, states, actions, rewards, next_states, done):
        """
        Store multiple transitions (from all agents).
        
        Args:
            states (list): List of states
            actions (list): List of actions
            rewards (list): List of rewards
            next_states (list): List of next states
            done (bool): Episode done flag
        """
        for i in range(len(states)):
            self.store_transition(states[i], actions[i], rewards[i], next_states[i], done)
    
    def train(self):
        """
        Train the policy network using experience replay.
        
        Returns:
            float: Training loss (None if buffer too small)
        """
        if len(self.replay_buffer) < self.batch_size:
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)
        
        # Current Q-values
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1))
        
        # Next Q-values (using target network)
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.discount_factor * next_q_values
        
        # Compute loss
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.update_counter += 1
        if self.update_counter % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        
        return loss.item()
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save(self, filepath):
        """
        Save model.
        
        Args:
            filepath (str): Path to save model
        """
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon
        }, filepath)
    
    def load(self, filepath):
        """
        Load model.
        
        Args:
            filepath (str): Path to load model from
        """
        checkpoint = torch.load(filepath)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
    
    def __repr__(self):
        """String representation."""
        return (f"SharedPolicyAgent(epsilon={self.epsilon:.3f}, "
                f"buffer_size={len(self.replay_buffer)})")




