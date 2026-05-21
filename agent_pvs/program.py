# COMP30024 Artificial Intelligence, Semester 1 2026
# Project Part B: Game Playing Agent

import time
import random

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
    Final/improved agent:
    Iterative deepening + alpha-beta + PVS + transposition table + killer moves.

    uses:
        - smart deterministic placement
        - bitboard state representation
        - iterative deepning
        - principal variation search
        - alpha-beta pruning
        - transposition table
        - killer move ordering 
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
        self.start_time = None
        self.nodes_explored = 0

        # Transposition Table: stores previously evaluated game states keyed by zobrist hash
        # Format: hash -> {'value': score, 'depth': search_depth, 'flag': 'EXACT'|'LOWERBOUND'|'UPPERBOUND'}
        self.transposition_table = {}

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
        is_red = self._color == PlayerColor.RED

        # get the current zobrist hash of the current board 
        current_hash = self._get_zobrist_hash(bit_state, is_red)

        # 3. TIME MANAGEMENT SETUP
        # read the actual time remaining from the referee and default to 180 if not found
        total_time_left = referee.get("time_remaining", 180.0)

        # allocate a safe fraction for this turn (5% of the total, capped at 3 seconds)
        # we substract 0.1s immediately as a strict safety buffer
        self.turn_time_limit = max(0.05, min(3.0, total_time_left * 0.05) - 0.1)

        # clear killer moves for the new turn
        self.killer_moves.clear()
        
        # keep transposition table across turns unless memory gets too large
        if len(self.transposition_table) > 500000: 
            self.transposition_table.clear()
        
        best_action = None

        # track the best move from the previous depth
        previous_best = None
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
        elif total_stacks > 12:
            max_reasonable_depth = 10
        # endgame: search exhaustively for the win/loss
        else:
            max_reasonable_depth = 24

        try:
            # iterative deepening: keep searching deeper until timeout
            while not self._is_time_up() and depth <= max_reasonable_depth:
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
        """
        self.board.apply_action(action)
    
    def _is_time_up(self) -> bool:
        """
        Helper to quickly check if we've exceeded our allocated turn time.
        """
        return (time.time() - self.start_time) >= self.turn_time_limit
    
    def _find_best_move(self, bit_state, depth, previous_best, current_hash):
        """
        Find the best move at the given depth using PVS with aspiration windows.
        This is the root of the negamax search tree. 
        Move ordering really impacts pruning efficiency.
        
        Args:
            bit_state: current board state as BitboardState
            depth : search depth for this iteration
            previous_best : best move from previous depth iteration (for move ordering)
            current_hash : zobrist hash of current position 
        
        Returns:
            best action found at this depth 
        """

        # check colour of our agent
        is_red = self.color == PlayerColor.RED

        # use aspiration window search
        if self.use_aspiration:
            best_action = self._aspiration_search(
                bit_state,
                depth,
                previous_best,
                current_hash,
                is_red
            )
        else:
            best_action = self._full_window_root_search(
                bit_state,
                depth,
                previous_best,
                current_hash,
                is_red,
            )
        
        return best_action
    
    def _full_window_root_search(self, bit_state, depth, previous_best, current_hash, is_red):
        """
        Root level search without aspiration windows.
        used to compare whether aspiration search is actually helping. 
        """

        moves = list(bit_state.generate_legal_states(
            is_red,
            current_hash,
            self.zobrist_table,
            self.zobrist_red_turn
        ))

        if not moves:
            return None, 0
        
        moves.sort(
            key=lambda move: self._score_move_ordering(
                before_state = bit_state,
                move_tuple = move,
                is_red_turn = is_red,
                previous_best = previous_best
            ),
            reverse = True
        )

        best_value = float("-inf")
        best_action = None
        
        alpha = float("-inf")
        beta = float("inf")

        for action, next_state, next_h in moves:
            if self._is_time_up():
                raise TimeoutError()
            
            if next_h is None:
                next_h = self._get_zobrist_hash(next_state, not is_red)

            value = -self._pvs(
                next_state,
                depth - 1,
                -beta,
                -alpha,
                not is_red,
                next_h,
                False
            )

            if value > best_value:
                best_value = value
                best_action = action 
            
            alpha = max(alpha, value)

        return best_action, best_value
    
    def _aspiration_search(self, bit_state, depth, previous_best, current_hash, is_red):
        """
        Root level search using aspiration windows for better pruning.
        starts with a narrow window around an estimated value, then expands if needed.
        tracks and returns both the best action and its value.
        
        args:
            bit_state : current board state
            depth : search depth
            previous_best : previous best move for move ordering 
            current_hash : zobrist hash
            is_red : is it red's turn
        
        returns:
            tuple of (best_action, best_value)
        """

        moves = list(bit_state.generate_legal_states(
                is_red,
                current_hash,
                self.zobrist_table,
                self.zobrist_red_turn
        ))

        moves.sort(
            key=lambda move: self._score_move_ordering(
                before_state=bit_state,
                move_tuple=move,
                is_red_turn=is_red,
                previous_best=previous_best
            ),
            reverse=True
        )

        # Initial aspiration window: start narrow, expand if needed
        # why 50? 
        aspiration_window = 50

        # try up to 3 times with expanding windows
        # why 3?
        for attempt in range(3):
            window_alpha = -aspiration_window
            window_beta = aspiration_window
            alpha = window_alpha
            beta = window_beta

            best_value = float('-inf')
            best_action = None
            found_fail_high = False

            for action, next_state, next_h in moves:
                if self._is_time_up():
                    raise TimeoutError()
                
                if next_h is None:
                    next_h = self._get_zobrist_hash(next_state, not is_red)
                
                if self.use_pvs:
                    value = -self._pvs(
                        next_state,
                        depth - 1,
                        -beta,
                        -alpha,
                        not is_red,
                        next_h,
                        False
                    )
                else:
                    value = -self._negamax(
                        next_state,
                        depth - 1,
                        -beta,
                        -alpha,
                        not is_red,
                        next_h
                    )
                
                if value > best_value:
                    best_value = value
                    best_action = action
                
                alpha = max(alpha, value)
                
                if alpha >= beta:
                    found_fail_high = True
                    break
        
            # If search succeeded within the window, return both action and value
            if window_alpha < best_value < window_beta and not found_fail_high:
                return best_action, best_value
            
            # Window failed, expand for next attempt
            aspiration_window *= 2
        
        # Final full-window search if aspiration windows failed
        # can't i just call the full window search function? 
        best_value = float('-inf')
        best_action = None

        for action, next_state, next_h in moves:
            if self._is_time_up():
                raise TimeoutError()
            
            if next_h is None:
                next_h = self._get_zobrist_hash(next_state, not is_red)
            
            value = -self._pvs(
                    next_state,
                    depth - 1,
                    float('-inf'),
                    float('inf'),
                    not is_red,
                    next_h,
                    False
                )
            
            if value > best_value:
                best_value = value
                best_action = action

        return best_action, best_value
    
    def _pvs(self, bit_state, depth, alpha, beta, is_red_turn, current_hash, is_root=False):
        """
        Principal Variation Search (PVS) with Null Window optimization.
        More efficient than standard alpha-beta pruning by using null windows [alpha, alpha+1]
        for all moves after the first one.
        
        The algorithm:
        1. Search first move with full window [alpha, beta]
        2. For remaining moves, search with null window [alpha, alpha+1]
        3. If null window search fails high (score >= beta), re-search with full window
        
        Args:
            bit_state: Current board state as BitboardState
            depth: Remaining search depth (0 = leaf node)
            alpha, beta: Alpha-beta bounds
            is_red_turn: Whose perspective we're evaluating from
            current_hash: Zobrist hash of current position
            is_root: Whether this is a root-level search (affects transposition table)
            
        Returns:
            Evaluation score from the perspective of the current player
        """
        
        alpha_orig = alpha
        self.nodes_explored += 1

        # 1. TRANSPOSITION TABLE LOOKUP
        # check if this game state has been searched before and stored in transposition table
        # so we can quickly cache the evaluation value 
        entry = self.transposition_table.get(current_hash)
        if entry and entry['depth'] >= depth:
            if entry['flag'] == 'EXACT':
                return entry['value']
            elif entry['flag'] == 'LOWERBOUND':
                alpha = max(alpha, entry['value'])
            elif entry['flag'] == 'UPPERBOUND':
                beta = min(beta, entry['value'])
            
            if alpha >= beta:
                return entry['value']
        
        # 2. TERMINAL STATE CHECK
        terminal_result = bit_state.is_terminal(is_red_turn)
        
        if terminal_result is not False:
            current_player_color = PlayerColor.RED if is_red_turn else PlayerColor.BLUE
            
            if isinstance(terminal_result, PlayerColor):
                if terminal_result == current_player_color:
                    return 10000 + depth
                else:
                    return -10000 - depth
            # stalemate is a draw 
            if terminal_result is True:
                return 0

        # 3. DEPTH LIMIT (LEAF NODE EVALUATION)
        if depth == 0:
            return self._evaluate_bitboard(bit_state, is_red_turn)
        
        # 4. MOVE GENERATION & ORDERING
        moves = list(bit_state.generate_legal_states(
            is_red_turn, 
            current_hash, 
            self.zobrist_table, 
            self.zobrist_red_turn
        ))

        # if no legal moves exist at a non-leaf node, this is a stalemate, which is a draw 
        if not moves:
            return 0

        if depth not in self.killer_moves:
            self.killer_moves[depth] = [None, None]
        
        # Cache reference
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
        first_move = True

        # PVS SEARCH: First move with full window, others with null window
        for action, next_state, next_h in moves:
            if self._is_time_up(): 
                raise TimeoutError()

            if next_h is None:
                next_h = self._get_zobrist_hash(next_state, not is_red_turn)

            if first_move:
                # First move: use full window
                val = -self._pvs(
                    bit_state = next_state, 
                    depht = depth - 1, 
                    alpha = -beta, 
                    beta = -alpha, 
                    is_red_turn = not is_red_turn, 
                    current_hash = next_h, 
                    )
                first_move = False
            else:
                # Null window search: [alpha, alpha+1]
                val = -self._pvs(
                    bit_state = next_state, 
                    depth = depth - 1, 
                    alpha = -alpha - 1, 
                    beta = -alpha, 
                    is_red_turn = not is_red_turn, 
                    current_hash = next_h
                    )
                
                # If null window fails high, we need a full re-search
                if val > alpha and val < beta:
                    val = -self._pvs(
                        bit_state=next_state, 
                        depth=depth - 1, 
                        alpha=-beta, 
                        # should beta = -alpha or -val? which one?
                        beta=-val, 
                        is_red_turn=not is_red_turn, 
                        current_hash=next_h
                        )
            
            # what is this best_value?
            if val > best_value:
                best_value = val
            
            # is this because alpha keeps udating to be bigger
            alpha = max(alpha, val)

            # CUTOFF: Prune remaining moves at this node
            if alpha >= beta:
                if action != self.killer_moves[depth][0]:
                    self.killer_moves[depth][1] = self.killer_moves[depth][0]
                    self.killer_moves[depth][0] = action
                break

        # 5. TRANSPOSITION TABLE STORAGE
        flag = 'EXACT'
        if best_value <= alpha_orig:
            flag = 'UPPERBOUND'
        elif best_value >= beta:
            flag = 'LOWERBOUND'
        self.transposition_table[current_hash] = {
            'value': best_value, 
            'depth': depth, 
            'flag': flag
        }

        return best_value
    
    def _terminal_or_leaf_value(self, bit_state, depth, is_red_turn):
        """
        Check if we're at a terminal or leaf value node
        """
        terminal_result = bit_state.is_terminal(is_red_turn)

        if terminal_result is not False:
            current_player = PlayerColor.RED if is_red_turn else PlayerColor.BLUE

            if isinstance(terminal_result, PlayerColor):
                if terminal_result == current_player:
                    return 10000 + depth
                return -10000 - depth
            
            if terminal_result is True:
                return 0
        
        if depth == 0:
            return self._evaluate_bitboard(bit_state, is_red_turn)
        
        return None

    def _token_counts(self, bit_state, is_red_turn):
        """
        Still have no clue what this function is for bro.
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
        O(N) static evaluation for placement phase to entirely avoid Negamax overhead.
        Prioritizes central control.
        """

        best_score = float('-inf')
        best_move = None
        center = BOARD_N // 2

        for move in self._get_placement_moves():
            r, c = move.coord.r, move.coord.c
            
            # Simple heuristic: Manhatten distance to the center of the board.
            # Negative because lower distance is better.
            dist_to_center = abs(r - center) + abs(c - center)
            score = -dist_to_center
            
            if score > best_score:
                best_score = score
                best_move = move
                
        return best_move if best_move else self._get_any_legal_move()

    def __str__(self) -> str:
        return f"PVSAgent({self._color.name})"