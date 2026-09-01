"""
Contextual bandit matching module using local Logistic-UCB agents.
========================================================

Provides online-learning matching agents and utility-provider interfaces.
Uses Logistic-UCB to trade off exploration and exploitation in bilateral matching.

Modules
----
- agent.py : Agent class with bandit learning state and methods
- bandit_matching.py : Bandit-driven decentralized matching algorithm
"""

from .agent import Agent
from .utility_provider import CachedScoreProvider, OnlineLLMScoreProvider, UtilityProvider

__all__ = [
    "Agent",
    "UtilityProvider",
    "CachedScoreProvider",
    "OnlineLLMScoreProvider",
]
