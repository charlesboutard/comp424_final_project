"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner, check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time
from types import SimpleNamespace

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        # Evaluation constants
        self.WEIGHTS = SimpleNamespace(
            big = 100_000,
            line = (0, 1, 10, 100),
            size = 5
        )

    def evaluate(self, board, reserves, player, opponent):
        """evaluation function for some board"""
        # TERMINAL STATES
        w = check_winner(board, opponent, WIN_LENGTH) # this should be moved in search
        if w == opponent: return -self.WEIGHTS.big
        if w == player: return self.WEIGHTS.big

        owners, sizes = top_view(board)
        score = 0

        # LINE COMPLETION + PIECE SIZE THREAT 
        for line in LINES[WIN_LENGTH]:
            p = o = 0 # how many pieces does each owner have on line
            p_size = o_size = 0 # cummulative size of each piece per owner on line
            for (r, c) in line:
                owner = owners[r, c]
                if owner == OBSTACLE: # if obstacle no need to update score since no threat
                    break
                elif owner == player:
                    p += 1
                    p_size += sizes[r, c] + 1
                elif owner == opponent:
                    o += 1
                    o_size += sizes[r, c] + 1
            else: # if p and o or not p and not o score is not affected since no threat/gain
                if p and not o: score += self.WEIGHTS.line[p] + p_size*self.WEIGHTS.size # more pieces in a row better, bigger pieces in line better
                elif o and not p: score -= self.WEIGHTS.line[o] + o_size*self.WEIGHTS.size

        return score
    
    #TODO: piece scoring, pieces left, gobbling potential
    
    def search(self, board, reserves, player, opponent, depth, alpha, beta, deadline):
        """minimax search with alpha beta prunning"""
        #calls evaluate
        pass

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        return random_move(board, reserves, player)
