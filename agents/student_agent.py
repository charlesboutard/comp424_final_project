"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner, check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time
from types import SimpleNamespace

class SearchTimeout(Exception): #lets us know when time is up
    pass
@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    order_moves = True
    order_depth = 3
    fast_win = True

    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.FLAT = [[r*BOARD_SIZE + c for (r, c) in line] for line in LINES[WIN_LENGTH]] # flatten LINES for faster access
        # Evaluation constants
        self.PIECE_VAL = (1, 2, 4)
        self.WEIGHTS = SimpleNamespace(
            big = 100_000,
            line = (0, 2, 15, 100),
            size = 3,
            material = 2,
            gobble_discount = 10,
            pin = 30
        )
        
    def top_quick(self, board):
        """Faster top access for evaluation function (no numpy)"""
        owners = [0] * (BOARD_SIZE * BOARD_SIZE)
        sizes = [-1] * (BOARD_SIZE * BOARD_SIZE)
        under = [0] * (BOARD_SIZE * BOARD_SIZE)
        for i, (s, m, l) in enumerate(board.reshape(BOARD_SIZE * BOARD_SIZE ,3).tolist()): # flatten board to 16
            if l:
                owners[i] = l
                if l != OBSTACLE:
                    sizes[i] = LARGE
                    under[i] = m or s
            elif m:
                owners[i] = m
                sizes[i] = MEDIUM
                under[i] = s
            elif s:
                owners[i] = s
                sizes[i] = SMALL
        return owners, sizes, under

    def evaluate(self, board, reserves, turn):
        """evaluation function for some board"""
        player, opponent = self.me, 3 - self.me
        pv = self.PIECE_VAL
        owners, sizes, unders = self.top_quick(board)
        res = reserves.tolist() # python list
        resp, reso = res[player], res[opponent]
        # eval weights quicker access
        WL = self.WEIGHTS.line 
        WS = self.WEIGHTS.size 
        WB = self.WEIGHTS.big
        WG = self.WEIGHTS.gobble_discount
        WM = self.WEIGHTS.material
        WP = self.WEIGHTS.pin
        
        max_reserve_p = LARGE if resp[LARGE] else MEDIUM if resp[MEDIUM] else SMALL if resp[SMALL] else -1
        max_reserve_o = LARGE if reso[LARGE] else MEDIUM if reso[MEDIUM] else SMALL if reso[SMALL] else -1
        
        top_sz_p = [0, 0, 0] # top piece sizes on board count per player
        top_sz_o = [0, 0, 0]
        for ow_i, sz_i in zip(owners, sizes):
            if ow_i == player: top_sz_p[sz_i] += 1
            elif ow_i == opponent: top_sz_o[sz_i] += 1
            
        best_p = max_reserve_p
        best_o = max_reserve_o
        if ALLOW_MOVES: # get biggest gobbler per player
            if top_sz_p[LARGE]: best_p = LARGE
            elif top_sz_p[MEDIUM]: best_p = max(max_reserve_p, MEDIUM)
            if top_sz_o[LARGE]: best_o = LARGE
            elif top_sz_o[MEDIUM]: best_o = max(max_reserve_o, MEDIUM)
        
        score = 0

        # LINE COMPLETION + PIECE SIZE THREAT 
        three_threat_p = 0
        three_threat_o = 0
        pinned_p = set()
        pinned_o = set()
        
        for line in self.FLAT:
            p = o = pcov = ocov = 0 # how many pieces does each owner have on line
            p_size = o_size = 0 # cummulative size of each piece per owner on line
            for i in line:
                owner = owners[i]
                if owner == OBSTACLE: # if obstacle no need to update score since no threat
                    break
                elif owner == player:
                    p += 1
                    p_size += pv[sizes[i]]
                    p_last = sizes[i]
                    if unders[i] == opponent: # hidden opponent
                        ocov += 1
                        ocov_cell = i
                elif owner == opponent:
                    o += 1
                    o_size += pv[sizes[i]]
                    o_last = sizes[i]
                    if unders[i] == player:
                        pcov += 1
                        pcov_cell = i
            else: # skip obstacle lines
                
                if p == WIN_LENGTH - 1: # case 3 pieces on one line player
                    if o == 0:
                        three_threat_p += 1
                        score += WL[p] + p_size*WS
                    if o > 0:
                        if pcov == 1: pinned_o.add(pcov_cell) # opp piece covers player piece, so opp piece pinned
                        best = max_reserve_p
                        if ALLOW_MOVES and best < LARGE: # check if we have piece on board out of line that can gobble opp piece
                            large_in_line = medium_in_line = 0
                            for i in line:
                                if owners[i] == player:
                                    if sizes[i] == LARGE: large_in_line += 1
                                    if sizes[i] == MEDIUM: medium_in_line += 1
                            if top_sz_p[LARGE] > large_in_line: best = LARGE # usable large outside of line
                            elif top_sz_p[MEDIUM] > medium_in_line: best = max(best, MEDIUM) 
                        if o_last < best: # opp piece gobbleable from reserves or board
                            three_threat_p += 1
                            score += WL[p] + p_size*WS - WG
                            
                elif o == WIN_LENGTH - 1: # case 3 pieces on one line opponent
                    if p == 0:
                        three_threat_o += 1
                        score -= WL[o] + o_size*WS
                    if p > 0:
                        if ocov == 1: pinned_p.add(ocov_cell)
                        best = max_reserve_o
                        if ALLOW_MOVES and best < LARGE:
                            large_in_line = medium_in_line = 0
                            for i in line:
                                if owners[i] == opponent:
                                    if sizes[i] == LARGE: large_in_line += 1
                                    if sizes[i] == MEDIUM: medium_in_line += 1
                            if top_sz_o[LARGE] > large_in_line: best = LARGE # usable large outside of line
                            elif top_sz_o[MEDIUM] > medium_in_line: best = max(best, MEDIUM) 
                        if p_last < best:
                            three_threat_o += 1
                            score -= WL[o] + o_size*WS - WG
                            
                # non three-threat cases
                elif p and not o: score += WL[p] + p_size*WS # more pieces in a row better, bigger pieces in line better
                elif o and not p: score -= WL[o] + o_size*WS
                elif p == WIN_LENGTH - 2 and o == 1 and o_last < best_p: score += (WL[p] + p_size*WS) // 2 # 2 of player + 1 of opponent gobbleable, //2 since gobble required
                elif o == WIN_LENGTH - 2 and p == 1 and p_last < best_o: score -= (WL[o] + o_size*WS) // 2
                
                # hidden line threat
                if pcov and p == WIN_LENGTH - 2 and o == pcov: score += (WL[WIN_LENGTH-1] - WL[p]) // 4 # 2 visible tops and at least one hidden is a latent threat (can get 3-threat in one move)
                if ocov and o == WIN_LENGTH - 2 and p == ocov: score -= (WL[WIN_LENGTH-1] - WL[o]) // 4 # p == ocov only considers cases where one hiden and one opp, or two hidden and two opp, so that opp piece without cover is excluded (weak)
                
        # Three threat and fork detection
        free_p = sum(top_sz_p) - len(pinned_p)
        free_o = sum(top_sz_o) - len(pinned_o)
        can_fill_p = max_reserve_p >= 0 or (ALLOW_MOVES and free_p > WIN_LENGTH - 1)# piece in reserve or non-pinned top piece in other line
        can_fill_o = max_reserve_o >= 0 or (ALLOW_MOVES and free_o > WIN_LENGTH - 1)
        if turn == player:
            if three_threat_p and can_fill_p: return WB // 2 # can win next move by line completion
            if three_threat_o >= 2: return -(WB // 2) # opponent wins by fork
        elif turn == opponent:
            if three_threat_o and can_fill_o: return -(WB // 2)
            if three_threat_p >= 2: return WB // 2
        
        # PIECE SCORING
        score += ((resp[0] + 2*resp[1] + 4*resp[2]) - (reso[0] + 2*reso[1] + 4*reso[2])) * WM # scores net difference in players reserve pieces weighted (1, 2, 4)
        
        # PINNED PENALTY
        score -= len(pinned_p) * WP
        score += len(pinned_o) * WP

        return score
    
    # Speed: 7.4 nano
    #TODO: central cell bonus (mask), specific strategies, bitboard/structural speedup
    
    def search(self, board, reserves, player, opponent, depth, alpha, beta, deadline, ply = 0):
        """minimax search with alpha beta prunning"""

        if deadline is not None and time.perf_counter() > deadline: #needed so if takes longer than deadline limit, doesn't return a made up number, exception raised instead
            raise SearchTimeout

        game_over_check_val = self.winner(board, opponent) #since search is ran recursively alternating max and min, last mover would be the opponent
        if game_over_check_val == self.me: #if winner is self.me, we start at max, so return max val
            return self.WEIGHTS.big
        elif game_over_check_val != 0: #returns min val
            return -self.WEIGHTS.big
        else: #game not over, continue 
            pass
        if ply >= MAX_PLIES: #if # of plies has reached the cap, game ends as draw
            return 0
        if depth == 0:
            return self.evaluate(board, reserves, player) # player = side to move at this leaf
        legalMoves = get_valid_moves(board, reserves, player)
        if not legalMoves: # if no legal moves left, current player loses
            if player == self.me:
                return -self.WEIGHTS.big
            else:
                return self.WEIGHTS.big
        legalMoves = self.ordered_moves(
            board, reserves, player, legalMoves, depth, deadline
        )
        if player == self.me: #if max node, initial best value is negative infinity
            best = float("-inf")
        else: #if min node, initial best value is positive infinity
            best = float("inf")
        for move in legalMoves: 
            board_copy, reserves_copy = copy_state(board, reserves) #since execute_move changes states, make copies first
            execute_move(board_copy, reserves_copy, player, move)
            val = self.search(board_copy, reserves_copy, opponent, player, depth - 1, alpha, beta, deadline, ply + 1) #recurse with players swapped, since min max alternate
            if player == self.me: #if max node, take max value
                best = max(best, val)
                alpha = max(alpha, best) #update alpha accordingly
                if alpha >= beta: #pruning test
                    break
            else: #if min node, take min node
                best = min(best, val)
                beta = min(beta, best) #update beta accordingly
                if alpha >= beta:
                    break
        return best
    
    def search_root(self, board, reserves, player, opponent, depth, deadline, ply = 0, first_move = None): #returns a move, unlike original search which only returns how good a position is via a value
        self.me = player
        legalMoves = get_valid_moves(board, reserves, player)
        legalMoves = self.ordered_moves(
            board, reserves, player, legalMoves, depth, deadline
        )
        if first_move is not None and first_move in legalMoves:
            legalMoves.remove(first_move)
            legalMoves.insert(0, first_move)
        best_move = None #remembers the best move
        best_value = float("-inf") 
        alpha = float("-inf")
        for move in legalMoves:
            board_copy , reserves_copy = copy_state(board, reserves)
            execute_move(board_copy, reserves_copy, player, move)
            val = self.search(board_copy, reserves_copy, opponent, player, depth - 1, alpha, float("inf"), deadline, ply + 1)
            if val > best_value: #there is no pruning since this is at the very top root, pruning only happens inside children
                best_move = move
                best_value = val
                alpha = val
            
        return (best_move, best_value)
    
    def fast_winner(self, board, last_mover): #using plain lists, faster way to check winner other than helper method
        owners = self.top_quick(board)[0]
        opp = 3 - last_mover
        mover_won = False
        for line in self.FLAT:
            first = owners[line[0]]
            if first == PLAYER_1 or first == PLAYER_2: #skip empty or obstacle starts
                for i in line:
                    if owners[i] != first:
                        break

                else:
                    if first == opp:
                        return opp #this targets the uncovering rule, where opponent wins first
                    mover_won = True
        return last_mover if mover_won else 0
                         
    def winner(self, board, last_mover):
        if self.fast_win:
            return self.fast_winner(board, last_mover)
        return check_winner(board, last_mover)

    def ordered_moves(self, board, reserves, player, moves, depth, deadline=None):
        """Order moves to improve alpha-beta pruning, respecting the deadline."""

        if deadline is not None and time.perf_counter() >= deadline:
            raise SearchTimeout

        if not self.order_moves:
            return moves

        if depth >= self.order_depth:
            scored = []

            for move in moves:
                # Stop if we've reached the search deadline
                if deadline is not None and time.perf_counter() >= deadline:
                    raise SearchTimeout

                board_copy, reserves_copy = copy_state(board, reserves)
                execute_move(board_copy, reserves_copy, player, move)

                winner = self.winner(board_copy, player)

                if winner != 0:
                    if winner == self.me:
                        score = self.WEIGHTS.big
                    else:
                        score = -self.WEIGHTS.big
                else:
                    score = self.evaluate(
                        board_copy, reserves_copy, 3 - player
                    )

                scored.append((score, move))

            # Check the deadline before sorting
            if deadline is not None and time.perf_counter() >= deadline:
                raise SearchTimeout

            if player == self.me:
                scored.sort(key=lambda item: item[0], reverse=True)
            else:
                scored.sort(key=lambda item: item[0])

            return [move for score, move in scored]

        # For shallow searches, prioritize larger pieces
        return sorted(moves, key=lambda move: move.size, reverse=True)

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        deadline = start + STEP_TIME_LIMIT - 0.35

        self.me = player

        if hasattr(self, "turn_number"):
            turn_number = self.turn_number
        else:
            turn_number = 0

        current_ply = 2 * turn_number + (player - 1)
        self.turn_number = turn_number + 1

        legal_moves = get_valid_moves(board, reserves, player)
        best_move = legal_moves[0]

        for move in legal_moves:
            if time.perf_counter() >= deadline:
                return best_move

            board_copy, reserves_copy = copy_state(board, reserves)
            execute_move(board_copy, reserves_copy, player, move)

            if check_winner(board_copy, player) == player:
                return move

        depth = 1

        while time.perf_counter() < deadline:
            try:
                candidate, score = self.search_root(board, reserves,
                    player, opponent, depth, deadline,
                    ply=current_ply,
                    first_move=best_move
                )

                if candidate is not None:
                    best_move = candidate

                if score >= self.WEIGHTS.big:
                    break

                depth += 1

            except SearchTimeout:
                break

        return best_move