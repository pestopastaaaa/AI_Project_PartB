# COMP30024 Artificial Intelligence, Semester 1 2026
# Project Part B: Game Playing Agent
#
# Standard negamax agent
# No PVS
# No aspiration window
# a bit more aggressive evaluation function 
# heuristic for placement as well
# with anti-draw pressure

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
    Standard negamax baseline agent.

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
        self.start_time = None
        self.nodes_explored = 0

        # evaluation weights 
        self._evaluation_weights = {
            "mobility_weight": 0.7,
            "material_weight": 13.0,
            "position_weight": 1.8,
            "threat_weight": 7.8,
            "stack_count_weight": 1.5,
            "opponent_stack_pressure_weight": 6.0,
            "mobility_diff_weight": 0.3,
            "singleton_penalty_weight": 18.0,
            "fragmentation_penalty_weight" : 8.0,
        }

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
        elif total_stacks > 6:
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

        # DEBUG
        print(
            f"[{self}] action={best_action}, "
            f"nodes={self.nodes_explored}, "
            f"tt={len(self.transposition_table)}, "
            f"time={time.time() - self.start_time:.3f}s"
        )
        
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
        # update exploration counter for statistics
        self.nodes_explored += 1

        # 1. TRANSPOSITION TABLE LOOKUP
        # Check if we've already evaluated this position at equal or greater depth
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
        # Check if the game is over (win, loss, or trapped)
        terminal_result = bit_state.is_terminal(is_red_turn)
        
        if terminal_result is not False:
            current_player_color = PlayerColor.RED if is_red_turn else PlayerColor.BLUE
            
            # CASE 1: One player has 0 pieces (wiped out)
            if isinstance(terminal_result, PlayerColor):
                if terminal_result == current_player_color:
                    return 10000 + depth  # Win: Higher depth = faster win is better
                else:
                    return -10000 - depth # Loss: Higher depth = slower loss is better

            # CASE 2: Stalemate is considered a draw 
            # with anti draw pressure
            # if i am ahead but the line ends in a draw, that is bad
            # if i am behind and can escape with a draw, that is good
            if terminal_result is True:
                return 0
            
                # static = self._evaluate_bitboard(bit_state, is_red_turn)

                # drawing whil ahead is bad, drawing while behind is acceptable
                """
                if static > 50:
                    return - 25
                elif static < -50:
                    return 25
                else:
                    return 0
                """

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
        # with anti draw pressure
        if not moves:
            return 0
            # static = self._evaluate_bitboard(bit_state, is_red_turn)
            """
            if static > 50:
                return -25
            elif static < -50:
                return 25
            else: 
                return 0 
            """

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
            # Time management: stop searching if time is up
            if self._is_time_up(): 
                raise TimeoutError()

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
        
        self.transposition_table[current_hash] = {
            'value': best_value, 
            'depth': depth, 
            'flag': flag
        }

        return best_value
    
    def _find_best_move(self, bit_state, depth, previous_best, current_hash):
        """
        Root search for standard negamax.
        Chooses the best legal action at the current depth.
        """

        is_red_turn = self.board.turn_color == PlayerColor.RED

        moves = list(bit_state.generate_legal_states(
            is_red_turn,
            current_hash,
            self.zobrist_table,
            self.zobrist_red_turn
        ))

        if not moves:
            return None

        is_red_turn = self.board.turn_color == PlayerColor.RED

        # Root move ordering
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
        best_value = float("-inf")

        alpha = float("-inf")
        beta = float("inf")

        for action, next_state, next_h in moves:
            if self._is_time_up():
                raise TimeoutError()

            if next_h is None:
                next_h = self._get_zobrist_hash(next_state, not is_red_turn)

            value = -self._negamax(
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

        return best_action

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
        score += enemy_removed * 12_000
        score -= my_lost * 18_000


        if isinstance(action, EatAction):
            #score += 2_000
            # increased to make it stronger
            # to investiage winning captures first
            score += 8_000 + enemy_removed * 12_000

        if isinstance(action, CascadeAction):
            # cascades are powerful, but dangerous if they fragment us
            score += 50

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
        - mobility difference
        - material difference
        - stack count difference
        - opponent stack pressure
        - central control
        - vulnerable height-1 stacks
        - endgame conversion pressure
        
        
        Uses optimized weights from OPTIMAL_WEIGHTS (set via agent_weights.py).
        
        Args:
            bit_state: Current board state as BitboardState
            is_red_turn: Whose turn it is (for determining friendly vs enemy pieces)
            
        Returns:
            Float score (positive = current player advantage, negative = disadvantage)
        """

        weights = self._evaluation_weights

        # 1. MOBILITY DIFFERENCE
        # Good positions are not just positions where we can move,
        # but positions where we have more options than the opponent.
        my_moves = self._count_legal_moves(bit_state, is_red_turn)
        opp_moves = self._count_legal_moves(bit_state, not is_red_turn)

        score = 0.0
        # mobility should matter, but not dominate material safety
        score += (my_moves - opp_moves) * weights['mobility_diff_weight']

        
        # 2. MATERIAL / STACK TRACKING
        my_stacks = 0
        opp_stacks = 0

        my_material = 0
        opp_material = 0

        my_singletons = 0
        opp_singletons = 0

        my_center_stacks = 0
        opp_center_stacks = 0

        my_max_height = 0
        opp_max_height = 0

        for i in range(64):
            height = bit_state.heights[i]
            if height == 0:
                continue  # Skip empty squares

            mask = 1 << i
                
            # Determine ownership: is this square's piece ours or enemy's?
            if is_red_turn:
                is_my_piece = bool(bit_state.red_bits & mask)
            else:
                is_my_piece = bool(bit_state.blue_bits & mask)
            
            r, c = divmod(i, BOARD_N)
            in_center = 2 <= r <= 5 and 2 <= c <= 5

            if is_my_piece:
                my_stacks += 1
                my_material += height
                my_max_height = max(my_max_height, height)

                if height == 1:
                    my_singletons += 1
                
                if in_center:
                    my_center_stacks += 1
            
            else:
                opp_stacks += 1
                opp_material += height
                opp_max_height = max(opp_max_height, height)

                if height == 1:
                    opp_singletons += 1
                
                if in_center:
                    opp_center_stacks += 1
            
        # 3. MATERIAL SCORE
        # Bigger total stack height is good
        material_diff = my_material - opp_material
        score += material_diff * weights['material_weight']
        
        # 4. STACK COUNT SCORE
        # More separate stacks usually means more board control and more options.
        stack_count_diff = my_stacks - opp_stacks
        score += stack_count_diff * weights["stack_count_weight"]

        # 5. CENTRAL CONTROL
        center_diff = my_center_stacks - opp_center_stacks
        score += center_diff * weights["position_weight"]

        # 6. SINGLETONS
        # Own R1/B1 stacks are very vulnerable
        # enemy singletons are useful targets
        singleton_penalty = weights.get("singleton_penalty_weight", weights["threat_weight"])
        score -= my_singletons * singleton_penalty
        score += opp_singletons * weights["threat_weight"]

        # 7. FRAGMENTATION PENALTY
        # if we have many stacks but low material per stack, we may have over-cascaded
        fragmentation_penalty = weights.get("fragmentation_penalty_weight", 0.0)

        if my_stacks > 0:
            my_avg_height = my_material / my_stacks
            if my_avg_height < 2.0:
                score -= fragmentation_penalty * my_stacks

        if opp_stacks > 0:
            opp_avg_height = opp_material / opp_stacks
            if opp_avg_height < 2.0:
                score += fragmentation_penalty * opp_stacks

        # 8. STRONG STACK PRESERVATION
        # keeping at least one large stack matters because it can eat/merge/force threats
        score += my_max_height * 2.0
        score -= opp_max_height * 2.0

        # 9. OPPONENT STACK PRESSURE
        # but only moderate
        # this rewards reducing opponent stack count without making the agent suicidal
        if opp_stacks > 0:
            score += (4 - min(opp_stacks, 4)) * weights["opponent_stack_pressure_weight"]

        # 10. ENDGAME CONVERSION PRESSURE
        # push harder only when we are materially ahead
        total_stacks = my_stacks + opp_stacks
        
        if total_stacks <= 5:
            if material_diff > 0:
                score += material_diff * 5.0
                score += max(0, stack_count_diff) * 6.0

                # incentive when opponent is down to one stack
                if opp_stacks == 1:
                    score += 35.0
            
            elif material_diff < 0:
                # if behind, survival/drawish positions are okey
                score += material_diff * 3.0

        # 9. WIN/LOSS PROXIMITY
        # these should rarely trigger here because terminal checks happen before eval,
        # but they make the eval safer if called directly
        if opp_stacks == 0:
            score += 5000.0
        
        if my_stacks == 0:
            score -= 5000.0
        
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
        return f"NegamaxAgent({self._color.name})"