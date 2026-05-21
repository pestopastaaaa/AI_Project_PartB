# COMP30024 Artificial Intelligence, Semester 1 2026
# Project Part B: Game Playing Agent
#
# PVS aspiration-window agent
# PVS enabled
# Aspiration windows enabled
# draw aware
# soft and hard time limits
# three fold repeition tracker
# draw aware to avoid repeition trap set up by opponent

import time
import random
from collections import OrderedDict

from referee_modified.game import (
    PlayerColor, 
    Coord,
    Action, 
    PlaceAction, 
    MoveAction, 
    EatAction, 
    CascadeAction
)
from referee_modified.game.board import Board
from referee_modified.game.constants import BOARD_N
from referee_modified.game.coord import CARDINAL_DIRECTIONS 
from .bitboard import BitboardState


class Agent:
    """
    PVS aspiration-window agent with soft/hard time limits,
    LRU-style transposition table eviction, and threefold repetition awareness.

    Uses:
    - smart deterministic placement
    - bitboard state representation
    - iterative deepning
    - standard negamax
    - alpha-beta pruning
    - transposition table
    - killer move ordering

    Baseline agent:
    Iterative deepening + standard negamax + alpha-beta pruning
    + transposition table + killer moves.
    """

    def __init__(self, color: PlayerColor, **referee: dict):
        """
        Initalising the agent with the colour it is playing as
        and setting up the board, the **referee dict
        contains the time_remaining and space_remaining metrics to use.
        
        We're also setting up the transposition table, the dict
        for the killer moves and the zobrist table for zobrist
        hashing.
        """

        # either Red or Blue
        self._color = color
        # start with an empty board
        self.board = Board()

        self.turn_time_limit = 0.0
        self.soft_time_limit = 0.0
        self.hard_time_limit = 0.0
        self.start_time = None
        self.nodes_explored = 0
        self.time_check_counter = 0

        # Threefold repetition tracker for real game history.
        # Key includes the board position AND side-to-move via Zobrist turn bit.
        # Placement phase positions are not counted.
        self.state_history = {}

        # evaluation weights 

        self._evaluation_weights = {
            "mobility_weight": 0.8963765899655962,
            "material_weight": 10.40255267196381,
            "position_weight": 1.9782186193202045,
            "threat_weight": 5.169176656512034,
            "stack_count_weight": 1.7275358196239762,
            "opp_elimination_weight": 19.90552321049267,
            "endgame_pursuit_weight": 6.0965041849961805,
            "material_diff_weight": 1.8621805921864243
        }

        # Transposition Table: stores previously evaluated game states keyed by zobrist hash
        # Format: hash -> {'value': score, 'depth': search_depth, 'flag': 'EXACT'|'LOWERBOUND'|'UPPERBOUND'}
        self.transposition_table = OrderedDict()
        self.tt_max_size = 500_000
        self.tt_evict_size = 100_000

        # Killer Heuristic: stores best cutoff moves at each depth
        # Format: depth -> [killer1, killer2] (or None values if not found yet)
        # Using dictionary instead of list for O(1) lookup and safety with .get()
        self.killer_moves = {}

        # Deterministic Zobrist hashing
        # important for deterministic behaviour across runs
        rng = random.Random(0)

        self.zobrist_table = {}
        self.max_stack_height_for_hash = 12

        for square in range(64):
            for color in [PlayerColor.RED, PlayerColor.BLUE]:
                for height in range(1, self.max_stack_height_for_hash + 1):
                    self.zobrist_table[(square, color, height)] = rng.getrandbits(64)

        self.zobrist_red_turn = rng.getrandbits(64)
    
    
    def action(self, **referee: dict) -> Action:
        """
        Called when it's your agent's turn. Returns the best action found
        using iterative deepening with time management.

        The **referee dict contains:
            - time_remaining: seconds left for this agent
            - space_remaining: MB of memory left
        """

        self.start_time = time.time()
        self.nodes_explored = 0

        # 1. THE PLACEMENT BYPASS
        # we don't use the search here, since pruning won't work here
        # as all the moves are evaluated equally 
        if self.board.phase.value == 0:
            return self._get_smart_placement_move()
        
        # 2. BITBOARD CONVERSION
        # we convert the dictionary based referee board into bits once per turn
        bit_state = BitboardState.from_referee_board(self.board._state)

        # check colour of current agent
        is_red = self.board.turn_color == PlayerColor.RED

        # get the current zobrist hash of the current board 
        current_hash = self._get_zobrist_hash(bit_state, is_red)

        # 3. TIME MANAGEMENT SETUP
        # each player has 180 seconds total
        # the game has at most 300 play turns total, not counting 8 placement turns
        total_time_left = referee.get("time_remaining", 180.0)

        # turn count doesn't include placement turns, so play turns start after 8 placements
        play_turns_so_far = max(0, self.board.turn_count - 8)

        # maximum play turns remaining in the whole game
        remaining_play_turns = max(1, 300 - play_turns_so_far)

        # roughly hald of the remaining play turns will be ours
        estimated_my_remaining_moves = max(8, remaining_play_turns // 2)

        # average safe budget per future move
        averadge_budget = total_time_left / estimated_my_remaining_moves

        # spend less than the average so we keep a reserve
        allocated = averadge_budget * 0.70

        # absolute cap so we don't burn too much in long games
        allocated = min(allocated, 1.35)

        # in very late sparse endgames, allow slightly more time, but still keep it bounded
        total_stacks_for_time = sum(
            1 for cell in self.board._state.values()
            if not cell.is_empty
        )

        if total_stacks_for_time <= 6:
            allocated = min(averadge_budget * 0.85, 1.60)
        
        # emergency lower bound
        allocated = max(0.04, allocated)

        # Soft limit: stop starting new iterative-deepening depths.
        # Hard limit: emergency cutoff inside the search.
        self.soft_time_limit = max(0.03, allocated * 0.80)
        self.hard_time_limit = max(0.04, allocated * 0.93)

        # Compatibility for older helpers: treat turn_time_limit as hard limit.
        self.turn_time_limit = self.hard_time_limit
        self.time_check_counter = 0

        # clear killer moves for the new turn
        self.killer_moves.clear()
        
        # Keep recent transposition-table entries across turns, but evict
        # old entries if memory/table size gets too large.
        self._prune_transposition_table()
        
        best_action = None

        # track the best move/value from the previous depth
        previous_best = None
        self._last_root_score = None
        depth = 1

        # DYNAMIC DEPTH MANAGEMENT 
        # we adjust the search depth based on game phase
        # fewer stacks means more straightforward evaluation, so we can search deeper
        total_stacks = sum(
            1 for cell in self.board._state.values()
            if not cell.is_empty
        )
        # early mid game: stay shallow to avoid timeout
        if total_stacks > 12:
            max_reasonable_depth = 6
        # mid late game: look further ahead as position clarifies
        elif total_stacks > 6:
            max_reasonable_depth = 10
        # endgame: search exhaustively for the win/loss
        # decreased a bit, because end game can also be searching too much if its a sparse board
        else:
            max_reasonable_depth = 14

        try:
            # iterative deepening: keep searching deeper until timeout
            while not self._soft_time_up() and depth <= max_reasonable_depth:
                action = self._find_best_move(bit_state, depth, previous_best, current_hash)

                if action is not None:
                    best_action = action
                    previous_best = action
                
                depth += 1

        except TimeoutError:
            # time is up, the current depth didn't finish, but we kept the best_action
            # we safely found in the *previous* fully completed depth iteration
            pass
            
        # fall back to any legal move if absolutely nothing was found
        if best_action is None:
            best_action = self._get_any_legal_move()

        return best_action
    
    def update(self, color: PlayerColor, action: Action, **referee: dict):
        """
        Called after each action (by either player). Updates your internal
        board state to stay in sync with the actual game.

        Threefold repetition counts only play-phase positions, and the
        same player to move matters. The Zobrist hash includes side-to-move.
        """
        self.board.apply_action(action)

        # Do not count placement-phase positions. After the final placement,
        # board.phase should become PLAY, so the initial play position is counted.
        if self.board.phase.value != 0:
            bit_state = BitboardState.from_referee_board(self.board._state)
            is_red_turn = self.board.turn_color == PlayerColor.RED
            current_hash = self._get_zobrist_hash(bit_state, is_red_turn)
            self.state_history[current_hash] = self.state_history.get(current_hash, 0) + 1
    
    def _elapsed(self) -> float:
        return time.time() - self.start_time

    def _soft_time_up(self) -> bool:
        """
        Soft bound: do not start another iterative-deepening depth.
        """
        return self._elapsed() >= self.soft_time_limit

    def _hard_time_up(self) -> bool:
        """
        Hard bound: abort inside search.
        """
        return self._elapsed() >= self.hard_time_limit

    def _is_time_up(self) -> bool:
        """
        Backwards-compatible alias for hard time bound.
        """
        return self._hard_time_up()

    def _check_hard_time(self):
        """
        Periodic hard-time check. Calling time.time() at every node is
        unnecessarily expensive, so only check every 128 calls.
        """
        self.time_check_counter += 1
        if self.time_check_counter & 127 == 0:
            if self._hard_time_up():
                raise TimeoutError()

    def _is_repetition_draw(self, current_hash: int) -> bool:
        """
        If a position has occurred twice in the real play-phase history,
        reaching it once more in the search would trigger threefold repetition.
        """
        return self.state_history.get(current_hash, 0) >= 2

    def _draw_value(self, bit_state, is_red_turn) -> float:
        """ 
        Calculate the value of a draw 
        """
        static = self._evaluate_bitboard(bit_state, is_red_turn)

        if static > 80:
            return -180.0

        if static < -80:
            return 80.0

        return -15.0

    def _tt_lookup(self, current_hash, depth, alpha, beta):
        """
        Transposition-table lookup with LRU refresh. Returns either
        (value, alpha, beta, True) for a usable cutoff/exact value, or
        (None, alpha, beta, False).
        """
        entry = self.transposition_table.get(current_hash)
        if entry is None:
            return None, alpha, beta, False

        self.transposition_table.move_to_end(current_hash)

        if entry['depth'] < depth:
            return None, alpha, beta, False

        if entry['flag'] == 'EXACT':
            return entry['value'], alpha, beta, True
        elif entry['flag'] == 'LOWERBOUND':
            alpha = max(alpha, entry['value'])
        elif entry['flag'] == 'UPPERBOUND':
            beta = min(beta, entry['value'])

        if alpha >= beta:
            return entry['value'], alpha, beta, True

        return None, alpha, beta, False

    def _tt_store(self, current_hash, value, depth, flag):
        """
        Store in TT and evict least-recently-used entries if needed.
        """
        self.transposition_table[current_hash] = {
            'value': value,
            'depth': depth,
            'flag': flag,
        }
        self.transposition_table.move_to_end(current_hash)

        if len(self.transposition_table) > self.tt_max_size:
            evict = min(self.tt_evict_size, len(self.transposition_table))
            for _ in range(evict):
                self.transposition_table.popitem(last=False)

    def _prune_transposition_table(self):
        """
        Partial LRU eviction. Avoid clearing the whole TT unless necessary.
        """
        if len(self.transposition_table) <= self.tt_max_size:
            return

        evict = min(self.tt_evict_size, len(self.transposition_table))
        for _ in range(evict):
            self.transposition_table.popitem(last=False)

    def _get_zobrist_hash(self, bit_state, is_red_turn):
        """
        Calculate zobrist hash from scratch by XORing all pieces on the board.
        Used when initializing the search or for states with missing cached hashes.
        
        Args:
            bit_state: BitboardState representing the current position
            is_red_turn: Boolean indicating whose turn it is
            
        Returns:
            64-bit zobrist hash value for this position
        """
        h = 0
        # XOR in the turn indicator
        if is_red_turn:
            h ^= self.zobrist_red_turn
        
        # XOR in all pieces on the board
        for i in range(64):
            height = bit_state.heights[i]
            if height > 0:
                # Determine piece color from bitboards
                color = PlayerColor.RED if (bit_state.red_bits >> i) & 1 else PlayerColor.BLUE
                # Use .get() with fallback of 0 to safely handle stacks exceeding MAX_STACK_HEIGHT
                h ^= self.zobrist_table.get((i, color, min(height, 12)), 0)
        return h
    
    def _negamax(self, bit_state, depth, alpha, beta, is_red_turn, current_hash):
        """
        Standard Negamax with alpha-beta pruning
        
        This implements the core minimax search algorithm with optimizations:
        - Transposition table caching to avoid re-evaluating positions
        - Killer move heuristic to prune more efficiently  
        - Alpha-beta pruning to cut off fruitless branches
        
        Returns the evaluation score from the perspective of the
        current player (higher = better for that player).
        
        Args:
            bit_state: Current board state as BitboardState
            depth: Remaining search depth (0 = leaf node)
            alpha, beta: Alpha-beta bounds
            is_red_turn: Whose perspective we're evaluating from
            current_hash: Zobrist hash of current position
        """

        alpha_orig = alpha
        self._check_hard_time()
        # update exploration counter for statistics
        self.nodes_explored += 1

        # 1. TERMINAL ELIMINATION CHECK
        # Elimination has precedence over repetition.
        terminal_result = bit_state.is_terminal(is_red_turn)
        if isinstance(terminal_result, PlayerColor):
            current_player_color = PlayerColor.RED if is_red_turn else PlayerColor.BLUE
            if terminal_result == current_player_color:
                return 10000 + depth
            return -10000 - depth

        # 1.5 THREEFOLD REPETITION CHECK
        # If this position has appeared twice in real play history, reaching it
        # in search would make the third occurrence and immediately draw.
        if self._is_repetition_draw(current_hash):
            return self._draw_value(bit_state, is_red_turn)

        # 2. TRANSPOSITION TABLE LOOKUP
        # Must happen after repetition check because repetition depends on
        # current game history and old TT values may not know about it.
        tt_value, alpha, beta, hit = self._tt_lookup(current_hash, depth, alpha, beta)
        if hit:
            return tt_value

        # 2.5 OTHER DRAW TERMINALS, e.g. stalemate if reported here.
        if terminal_result is True:
            return self._draw_value(bit_state, is_red_turn)

        # 3. DEPTH LIMIT (LEAF NODE EVALUATION)
        if depth == 0:
            # Evaluate position statically from current player's perspective
            return self._evaluate_bitboard(bit_state, is_red_turn)
        
        # 4. MOVE GENERATION & ORDERING
        moves = list(bit_state.generate_legal_states(
            is_red_turn,
            current_hash,
            self.zobrist_table,
            self.zobrist_red_turn
        ))

        # no legal moves = stalemate = draw
        if not moves:
            return self._draw_value(bit_state, is_red_turn)

        # Initialize killer moves list for this depth if needed
        if depth not in self.killer_moves:
            self.killer_moves[depth] = [None, None]
        
        killers = self.killer_moves[depth]
        
        moves.sort(
            key=lambda move: self._score_move_ordering(
                before_state=bit_state,
                move_tuple=move,
                is_red_turn=is_red_turn,
                killers=killers
            ),
            reverse=True
        )

        best_value = float('-inf')

        # NEGAMAX + ALPHA-BETA PRUNING SEARCH
        for action, next_state, next_h in moves:
            # Periodic hard-time check
            self._check_hard_time()

            # Compute zobrist hash incrementally (or from scratch if needed)
            if next_h is None:
                next_h = self._get_zobrist_hash(next_state, not is_red_turn)

            # Recursive negamax call with negated alpha-beta bounds and flipped player
            val = -self._negamax(
                next_state, 
                depth - 1, 
                -beta, 
                -alpha, 
                not is_red_turn, 
                next_h
            )
            
            # Track best value found so far
            if val > best_value:
                best_value = val
            
            alpha = max(alpha, val)

            # CUTOFF: Prune remaining moves at this node
            if alpha >= beta:
                # Store this move as a killer move for future move ordering
                if action != self.killer_moves[depth][0]:
                    self.killer_moves[depth][1] = self.killer_moves[depth][0]
                    self.killer_moves[depth][0] = action
                break

        # 5. TRANSPOSITION TABLE STORAGE
        # Store evaluation result with appropriate bound flag
        flag = 'EXACT'
        if best_value <= alpha_orig:
            flag = 'UPPERBOUND'  # Upper bound: value is worse than alpha
        elif best_value >= beta:
            flag = 'LOWERBOUND'  # Lower bound: value is better than beta
        
        self._tt_store(current_hash, best_value, depth, flag)

        return best_value
    
    def _pvs(self, bit_state, depth, alpha, beta, is_red_turn, current_hash):
        """
        Principal Variation Search (PVS), also called NegaScout.

        This is the same negamax perspective as _negamax(): the returned score is
        from the perspective of the player to move at this node.

        Difference from standard negamax:
        - the first child is searched with the normal full alpha-beta window
        - later children are first searched with a tiny/null window
        - if a null-window search looks promising, it is re-searched fully
        """

        alpha_orig = alpha
        beta_orig = beta
        self._check_hard_time()
        self.nodes_explored += 1

        # 1. TERMINAL ELIMINATION CHECK
        # Elimination has precedence over repetition.
        terminal_result = bit_state.is_terminal(is_red_turn)
        if isinstance(terminal_result, PlayerColor):
            current_player_color = PlayerColor.RED if is_red_turn else PlayerColor.BLUE
            if terminal_result == current_player_color:
                return 10000 + depth
            return -10000 - depth

        # 1.5 THREEFOLD REPETITION CHECK
        # If the same play-phase position with the same side-to-move has
        # already occurred twice, reaching it now is an immediate draw.
        if self._is_repetition_draw(current_hash):
            return self._draw_value(bit_state, is_red_turn)

        # 2. TRANSPOSITION TABLE LOOKUP
        # Must happen after repetition because TT values are history-independent.
        tt_value, alpha, beta, hit = self._tt_lookup(current_hash, depth, alpha, beta)
        if hit:
            return tt_value

        # 2.5 OTHER DRAW TERMINALS, e.g. stalemate if reported here.
        if terminal_result is True:
            return self._draw_value(bit_state, is_red_turn)

        # 3. DEPTH LIMIT
        if depth == 0:
            return self._evaluate_bitboard(bit_state, is_red_turn)

        # 4. MOVE GENERATION + ORDERING
        moves = list(bit_state.generate_legal_states(
            is_red_turn,
            current_hash,
            self.zobrist_table,
            self.zobrist_red_turn
        ))

        if not moves:
            return self._draw_value(bit_state, is_red_turn)

        if depth not in self.killer_moves:
            self.killer_moves[depth] = [None, None]

        killers = self.killer_moves[depth]

        moves.sort(
            key=lambda move: self._score_move_ordering(
                before_state=bit_state,
                move_tuple=move,
                is_red_turn=is_red_turn,
                killers=killers
            ),
            reverse=True
        )

        best_value = float('-inf')
        first_child = True

        for action, next_state, next_h in moves:
            self._check_hard_time()

            if next_h is None:
                next_h = self._get_zobrist_hash(next_state, not is_red_turn)

            if first_child:
                # First child gets a normal full alpha-beta window.
                value = -self._pvs(
                    next_state,
                    depth - 1,
                    -beta,
                    -alpha,
                    not is_red_turn,
                    next_h
                )
                first_child = False
            else:
                # Later children get a null-window search first.
                value = -self._pvs(
                    next_state,
                    depth - 1,
                    -alpha - 1,
                    -alpha,
                    not is_red_turn,
                    next_h
                )

                # If the null-window search says this move may improve alpha,
                # re-search it with the full current window.
                if alpha < value < beta:
                    value = -self._pvs(
                        next_state,
                        depth - 1,
                        -beta,
                        -alpha,
                        not is_red_turn,
                        next_h
                    )

            if value > best_value:
                best_value = value

            alpha = max(alpha, value)

            if alpha >= beta:
                if action != self.killer_moves[depth][0]:
                    self.killer_moves[depth][1] = self.killer_moves[depth][0]
                    self.killer_moves[depth][0] = action
                break

        # 5. TRANSPOSITION TABLE STORAGE
        flag = 'EXACT'
        if best_value <= alpha_orig:
            flag = 'UPPERBOUND'
        elif best_value >= beta_orig:
            flag = 'LOWERBOUND'

        self._tt_store(current_hash, best_value, depth, flag)

        return best_value

    def _find_best_move(self, bit_state, depth, previous_best, current_hash):
        """
        Root search using aspiration windows around the previous completed
        iterative-deepening score.

        If there is no previous score yet, this falls back to a full-window PVS
        search. If the aspiration window fails low/high, the window expands and
        eventually falls back to full-window search.
        """

        is_red_turn = self.board.turn_color == PlayerColor.RED

        estimate = getattr(self, "_last_root_score", None)
        if estimate is None:
            best_action, best_value = self._pvs_root_search(
                bit_state=bit_state,
                depth=depth,
                previous_best=previous_best,
                current_hash=current_hash,
                is_red_turn=is_red_turn,
                alpha=float('-inf'),
                beta=float('inf')
            )
            self._last_root_score = best_value
            return best_action

        window = 50.0

        # Expand a few times before falling back to full window.
        for _ in range(4):
            alpha = estimate - window
            beta = estimate + window

            best_action, best_value = self._pvs_root_search(
                bit_state=bit_state,
                depth=depth,
                previous_best=previous_best,
                current_hash=current_hash,
                is_red_turn=is_red_turn,
                alpha=alpha,
                beta=beta
            )

            # Search succeeded inside the window.
            if alpha < best_value < beta:
                self._last_root_score = best_value
                return best_action

            # Search failed low/high, so expand around the returned value.
            estimate = best_value
            window *= 2.5

        # Final safety fallback: full-window PVS root search.
        best_action, best_value = self._pvs_root_search(
            bit_state=bit_state,
            depth=depth,
            previous_best=previous_best,
            current_hash=current_hash,
            is_red_turn=is_red_turn,
            alpha=float('-inf'),
            beta=float('inf')
        )
        self._last_root_score = best_value
        return best_action

    def _pvs_root_search(
        self,
        bit_state,
        depth,
        previous_best,
        current_hash,
        is_red_turn,
        alpha,
        beta
    ):
        """
        Root-level PVS search with a supplied alpha-beta window.
        Returns (best_action, best_value).
        """

        moves = list(bit_state.generate_legal_states(
            is_red_turn,
            current_hash,
            self.zobrist_table,
            self.zobrist_red_turn
        ))

        if not moves:
            return None, 0

        moves.sort(
            key=lambda move: self._score_move_ordering(
                before_state=bit_state,
                move_tuple=move,
                is_red_turn=is_red_turn,
                killers=None,
                previous_best=previous_best
            ),
            reverse=True
        )

        best_action = None
        best_value = float('-inf')
        first_child = True

        for action, next_state, next_h in moves:
            self._check_hard_time()

            if next_h is None:
                next_h = self._get_zobrist_hash(next_state, not is_red_turn)

            if first_child:
                value = -self._pvs(
                    next_state,
                    depth - 1,
                    -beta,
                    -alpha,
                    not is_red_turn,
                    next_h
                )
                first_child = False
            else:
                value = -self._pvs(
                    next_state,
                    depth - 1,
                    -alpha - 1,
                    -alpha,
                    not is_red_turn,
                    next_h
                )

                if alpha < value < beta:
                    value = -self._pvs(
                        next_state,
                        depth - 1,
                        -beta,
                        -alpha,
                        not is_red_turn,
                        next_h
                    )

            if value > best_value:
                best_value = value
                best_action = action

            alpha = max(alpha, value)

            if alpha >= beta:
                break

        return best_action, best_value

    def _token_counts(self, bit_state, is_red_turn):
        """
        Used inside _score_move_ordering() to compare materials before and after a move.
        Just helps alpha-beta prune faster by trying promising moves first. 
        """
        my_bits = bit_state.red_bits if is_red_turn else bit_state.blue_bits
        opp_bits = bit_state.blue_bits if is_red_turn else bit_state.red_bits

        my_total = 0
        opp_total = 0

        for i in range(64):
            h = bit_state.heights[i]
            if h == 0:
                continue

            mask = 1 << i
            if my_bits & mask:
                my_total += h
            elif opp_bits & mask:
                opp_total += h

        return my_total, opp_total

    def _score_move_ordering(self, before_state, move_tuple, is_red_turn, killers=None, previous_best=None):
        """
        Does the move ordering, pretty important for efficient alpha beta pruning.
        """
        action, after_state, _ = move_tuple

        score = 0

        if previous_best is not None and action == previous_best:
            score += 2_000_000

        if killers is not None:
            if action == killers[0]:
                score += 1_000_000
            elif action == killers[1]:
                score += 500_000

        before_my, before_opp = self._token_counts(before_state, is_red_turn)
        after_my, after_opp = self._token_counts(after_state, is_red_turn)

        enemy_removed = before_opp - after_opp
        my_lost = before_my - after_my

        # Most important tactical signal: material swing
        score += enemy_removed * 10_000
        score -= my_lost * 12_000

        if isinstance(action, EatAction):
            score += 2_000

        if isinstance(action, CascadeAction):
            score += 500

        if isinstance(action, MoveAction):
            score += 100

        return score
    
    def _count_legal_moves(self, bit_state: BitboardState, is_red_turn: bool) -> int:
        """
        Count legal moves without doing Zobrist hash updates.
        Used inside evaluation, so it must be cheap.
        """
        count = 0
        for _ in bit_state.generate_legal_states(is_red_turn):
            count += 1
        return count

    def _evaluate_bitboard(self, bit_state: BitboardState, is_red_turn: bool) -> float:
        """
        Static evaluation of a position using the bitboard representation.
        Used when search depth limit is reached. Returns score from current player's perspective.
        
        Evaluation factors:
        1. Mobility: More legal moves = better (flexibility)
        2. Material: Stack height = power (bigger stacks are stronger)
        3. Position: Central control bonus (center squares have strategic value)
        4. Threat: Small stacks (height=1) are vulnerable to being eaten

        Added small endgame conversion features:
        - if ahead in sparse positions, chase enemy stacks
        - reward reducing opponent stack count
        - avoid being too draw-passive in endgames
        
        Uses optimized weights from OPTIMAL_WEIGHTS (set via agent_weights.py).
        
        Args:
            bit_state: Current board state as BitboardState
            is_red_turn: Whose turn it is (for determining friendly vs enemy pieces)
            
        Returns:
            Float score (positive = current player advantage, negative = disadvantage)
        """

        # 1. MOBILITY BONUS
        # Count legal moves: more options = better position for tactical flexibility
        my_moves = self._count_legal_moves(bit_state, is_red_turn)
        score = my_moves * self._evaluation_weights['mobility_weight']

        my_material = 0
        opp_material = 0

        my_stacks = 0
        opp_stacks = 0

        my_coords = []
        opp_coords = []
        
        # 2. EVALUATE ALL PIECES
        # Iterate through all 64 squares of the board
        for i in range(64):
            height = bit_state.heights[i]
            if height == 0:
                continue  # Skip empty squares
                
            # Determine ownership: is this square's piece ours or enemy's?
            is_my_piece = False
            if is_red_turn:
                is_my_piece = bool((bit_state.red_bits >> i) & 1)
            else:
                is_my_piece = bool((bit_state.blue_bits >> i) & 1)
            
            # Multiplier: +1 for our pieces, -1 for enemy pieces
            multiplier = 1 if is_my_piece else -1
            
            # 2a. MATERIAL SCORE: Stack height = piece strength
            # Bigger stacks are much stronger (can eat/merge better)
            score += multiplier * height * self._evaluation_weights['material_weight']
            
            # 2b. POSITION BONUS: Control central squares
            # Convert array index to board coordinates
            r, c = divmod(i, 8)  # BOARD_N = 8
            if 2 <= r <= 5 and 2 <= c <= 5:  # Inner 4x4 center region
                score += multiplier * self._evaluation_weights['position_weight']
                
            # 2c. THREAT EVALUATION: Single stacks are vulnerable
            # Height-1 stacks can be eaten by any opponent stack
            if height == 1:
                score -= multiplier * self._evaluation_weights['threat_weight']

            # 2d. ENDGAME CONVERSION: In sparse positions, material reduction can be good
            if is_my_piece:
                my_material += height
                my_stacks += 1
                my_coords.append((r, c))
            else:
                opp_material += height
                opp_stacks += 1
                opp_coords.append((r, c))
        
        material_diff = my_material - opp_material
        stack_diff = my_stacks - opp_stacks
        total_stacks = my_stacks + opp_stacks

        # mild stack count pressure
        # this helps convert games without making the agent over-fragment
        score += stack_diff * self._evaluation_weights['stack_count_weight']

        # opponent elimination pressure
        # smaller opponent stack count should feel increasingly good
        if opp_stacks > 0:
            score += self._evaluation_weights['opp_elimination_weight'] / opp_stacks
        
        # endgame conversion/pursuit
        # if we are ahead in a sparse position, chase enemy stacks more aggressively
        # actively close distance to enemy stacks
        if total_stacks <= 8 and material_diff > 0 and my_coords and opp_coords:
            min_dist = min(
                abs(mr - or_) + abs(mc - oc)
                for mr, mc in my_coords
                for or_, oc in opp_coords
            )

            # closer is better when we are ahead
            score += max(0, 8 - min_dist) * self._evaluation_weights['endgame_pursuit_weight'] * 5
            
            # if opponent is down to 1-2 stacks, push harder
            if opp_stacks <= 2:
                score += (3 - opp_stacks) * self._evaluation_weights['endgame_pursuit_weight'] * 5
                score += max(0, 8 - min_dist) * self._evaluation_weights['endgame_pursuit_weight'] * 2

        # if we are ahead materially preserve that lead because turn limit can also produce a win by token count
        if material_diff > 0:
            score += material_diff * self._evaluation_weights['material_diff_weight']

        return score 
    
    def _get_any_legal_move(self) -> Action:
        """
        Fallback: return first legal move.
        """

        moves = self._get_legal_moves_ordered()
        return moves[0] if moves else None
    
    def _get_legal_moves_ordered(self) -> list[Action]:
        """
        Generate legal moves, roughly ordered by tactical value.
        Prioritise: captures > cascades> moves
        """

        # PLACEMENT PHASE
        if self.board.phase.value == 0:
            return self._get_placement_moves()
        
        # PLAY phase
        captures = []
        cascades = []
        moves = []

        # DYNAMIC PERSPECTIVE: Get the player and opponent for the CURRENT simulated turn
        current_player = self.board.turn_color
        simulated_opponent = current_player.opponent

        for coord, cell in self.board._state.items():
            if cell.color != current_player:
                continue

            for direction in CARDINAL_DIRECTIONS:
                try: 
                    dest = coord + direction
                except ValueError:
                    continue
                
                dest_cell = self.board._state[dest]

                # EAT (capture) - high priority
                if (dest_cell.color == simulated_opponent and cell.height >= dest_cell.height):
                    captures.append(EatAction(coord, direction))
                
                # MOVE - lower priority
                elif (dest_cell.is_empty or dest_cell.color == current_player):
                    moves.append(MoveAction(coord, direction))
                
            # CASCADE - medium priority
            if cell.height >= 2:
                for direction in CARDINAL_DIRECTIONS:
                    cascades.append(CascadeAction(coord, direction))
        
        return captures + cascades + moves

    def _get_placement_moves(self) -> list[Action]:
        """
        Generate valid placement moves during placement phase.
        """

        moves = []
        for r in range(BOARD_N):
            for c in range(BOARD_N):
                coord = Coord(r, c)
                if not self.board._cell_empty(coord):
                    continue

                # first move of the game: can place anywhere
                if self.board.turn_count == 0:
                    moves.append(PlaceAction(coord))
                # subsequent moves: can't be adjacent to oppponent
                elif not self.board._is_adjacent_to_opponent(coord):
                    moves.append(PlaceAction(coord))
                    
        return moves
    
    def _get_smart_placement_move(self) -> Action:
        """
        Strong deterministic placement heuristic.

        Goals:
        - prefer central control, but not blindly
        - build a flexible shape with our existing stacks
        - avoid over-clustering
        - avoid edge/corner placements unless necessary
        - keep enough spacing so cascades and movement remain useful
        - use deterministic tie-breaking so experiments are reproducible

        This only affects the placement phase. Once placement is over,
        the normal negamax search is used.
        """

        legal_moves = self._get_placement_moves()
        if not legal_moves:
            return self._get_any_legal_move()

        current_player = self.board.turn_color
        opponent = current_player.opponent

        best_score = float("-inf")
        best_move = None
        best_tiebreak = None

        for move in legal_moves:
            coord = move.coord
            score = self._score_placement_coord(coord, current_player, opponent)

            # Deterministic tie-break:
            # prefer more central squares, then stable row/col order.
            center_key = self._distance_to_board_center(coord)
            tiebreak = (-center_key, -coord.r, -coord.c)

            if score > best_score or (score == best_score and tiebreak > best_tiebreak):
                best_score = score
                best_move = move
                best_tiebreak = tiebreak

        return best_move if best_move is not None else legal_moves[0]

    def _score_placement_coord(
        self,
        coord: Coord,
        current_player: PlayerColor,
        opponent: PlayerColor
    ) -> float:
        """
        Score a candidate placement square.

        This is deliberately cheap because placement happens often but
        does not need full search.
        """

        r, c = coord.r, coord.c

        score = 0.0

        # 1. Centrality: strong preference for the 4x4 centre,
        # but not only the exact middle.
        dist_center = self._distance_to_board_center(coord)
        score += 18.0 - 3.0 * dist_center

        if 2 <= r <= 5 and 2 <= c <= 5:
            score += 8.0

        # 2. Avoid corners/edges a bit.
        # Edges can reduce future mobility/cascade options.
        if r == 0 or r == BOARD_N - 1:
            score -= 5.0
        if c == 0 or c == BOARD_N - 1:
            score -= 5.0

        if (r in (0, BOARD_N - 1)) and (c in (0, BOARD_N - 1)):
            score -= 8.0

        # 3. Relationship to own and opponent pieces.
        own_distances = []
        opp_distances = []

        adjacent_own = 0
        adjacent_opp = 0
        nearby_own = 0
        nearby_opp = 0

        for other_coord, cell in self.board._state.items():
            if cell.is_empty:
                continue

            d = abs(coord.r - other_coord.r) + abs(coord.c - other_coord.c)

            if cell.color == current_player:
                own_distances.append(d)
                if d == 1:
                    adjacent_own += 1
                if d <= 2:
                    nearby_own += 1
            elif cell.color == opponent:
                opp_distances.append(d)
                if d == 1:
                    adjacent_opp += 1
                if d <= 2:
                    nearby_opp += 1

        # Note: the referee already disallows illegal adjacency to opponent
        # after the first turn, but this keeps the heuristic robust.
        score -= adjacent_opp * 100.0
        score -= nearby_opp * 8.0

        # Build a connected-but-not-cramped shape:
        # distance 2 from own pieces is usually nice,
        # direct adjacency is okay but too much clustering is bad.
        score += nearby_own * 4.0
        score += adjacent_own * 2.0

        if adjacent_own >= 2:
            score -= 6.0 * (adjacent_own - 1)

        if nearby_own >= 3:
            score -= 4.0 * (nearby_own - 2)

        # 4. Prefer being reasonably near our existing group, if we have one.
        # Avoid placing isolated stacks miles away.
        if own_distances:
            min_own_dist = min(own_distances)
            avg_own_dist = sum(own_distances) / len(own_distances)

            # Best zone is usually distance 2-3 from nearest own stack.
            if min_own_dist == 1:
                score += 2.0
            elif min_own_dist == 2:
                score += 8.0
            elif min_own_dist == 3:
                score += 5.0
            else:
                score -= 4.0 * (min_own_dist - 3)

            # Mild penalty for spreading too far.
            score -= 0.8 * avg_own_dist

        # 5. Prefer not to be too close to opponent, but also not completely
        # passive. Distance 3-4 is often a good fighting distance.
        if opp_distances:
            min_opp_dist = min(opp_distances)

            if min_opp_dist <= 1:
                score -= 100.0
            elif min_opp_dist == 2:
                score -= 10.0
            elif min_opp_dist == 3:
                score += 3.0
            elif min_opp_dist == 4:
                score += 2.0

        # 6. Local future mobility: count empty neighbouring squares.
        # A placed stack wants room to move/cascade later.
        empty_neighbours = 0
        own_neighbours = 0

        for direction in CARDINAL_DIRECTIONS:
            try:
                n_coord = coord + direction
            except ValueError:
                continue

            n_cell = self.board._state[n_coord]
            if n_cell.is_empty:
                empty_neighbours += 1
            elif n_cell.color == current_player:
                own_neighbours += 1

        score += empty_neighbours * 2.5
        score += own_neighbours * 1.0

        return score

    def _distance_to_board_center(self, coord: Coord) -> float:
        """
        Manhattan-like distance to the nearest of the four central squares.

        On an 8x8 board there is no single centre square, so use the
        2x2 centre: (3,3), (3,4), (4,3), (4,4).
        """

        central_squares = [
            (BOARD_N // 2 - 1, BOARD_N // 2 - 1),
            (BOARD_N // 2 - 1, BOARD_N // 2),
            (BOARD_N // 2, BOARD_N // 2 - 1),
            (BOARD_N // 2, BOARD_N // 2),
        ]

        return min(
            abs(coord.r - cr) + abs(coord.c - cc)
            for cr, cc in central_squares
        )

    def __str__(self) -> str:
        return f"PVSAspirationTimedAgent({self._color.name})"