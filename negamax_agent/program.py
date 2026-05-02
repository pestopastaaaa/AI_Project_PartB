# COMP30024 Artificial Intelligence, Semester 1 2026
# Project Part B: Game Playing Agent

import time

from referee.game import PlayerColor, Coord, Direction, \
    Action, PlaceAction, MoveAction, EatAction, CascadeAction
from referee.game.board import Board, GamePhase
from referee.game.constants import BOARD_N, PLACEMENT_TURNS, MAX_TURNS, INITIAL_STACK_HEIGHT
from referee.game.coord import CARDINAL_DIRECTIONS 

class Agent:
    """
    A game-playing agent that uses Negamax with alpha-beta pruning
    and iterative deepening search (IDS)
    """

    def __init__(self, color: PlayerColor, **referee: dict):
        """
        An agent must be initialised with its colour.
        We need to set up the board.
        The **referee dict contains time_remaining and space_remaining metrics
        """
        # either Red or Blue
        self._color = color
        # start with an empty board
        self.board = Board()
        self.opponent_color = color.opponent
        self.turn_time_limit = 0.0
        self.start_time = None
        self.nodes_explored = 0

        # for transposition table to store previously evaluated game states
        # TO-DO!
        self.transposition_table = {}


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
        # Do not use tree search here. Pruning won't work because all moves evaluate equally.
        if self.board.phase.value == 0:
            return self._get_smart_placement_move()
        
        # 2. TIME MANAGEMENT SETUP
        # Read the actual time remaining from the referee, default to 180 if not found
        total_time_left = referee.get("time_remaining", 180.0)

        # Allocate a safe fraction for THIS turn (e.g., 5% of total, capped at 3 seconds)
        # We subtract 0.1s immediately as a strict safety buffer.
        self.turn_time_limit = min(3.0, total_time_left * 0.05) - 0.1

        best_action = None
        # track the best move from previous depth 
        previous_best = None
        depth = 1

        # DYNAMIC DEPTH MANAGEMENT
        total_stacks = len(self.board._state)
        if total_stacks > 12:
            max_reasonable_depth = 6  # Mid-game: stay shallow to avoid timeout
        elif total_stacks > 6:
            max_reasonable_depth = 10 # Late-game: look further ahead
        else:
            max_reasonable_depth = 24 # Endgame: search for the win/loss

        try:
            # Iterative deepening: keep searching deeper until timeout
            while not self._is_time_up() and depth <= max_reasonable_depth:
                action = self._find_best_move(depth, previous_best)

                if action:
                    best_action = action 
                    previous_best = action

                depth += 1

        except TimeoutError:
            # Time is up! The current depth didn't finish, but we keep the best_action 
            # we safely found in the *previous* fully-completed depth iteration.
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

    
    def _find_best_move(self, depth, previous_best) -> Action | None:
        """
        Find the best move at the given depth using negamax with alpha-beta pruning.
        """
        best_value = float('-inf')
        best_action = None
        alpha = float('-inf')
        beta = float('inf')

        # get legal moves in roughly ordered way
        moves = self._get_legal_moves_ordered()
        if previous_best in moves:
            moves.remove(previous_best)
            moves.insert(0, previous_best) # move the previous best to the front for better pruning

        for move in moves:
            # make move
            self.board.apply_action(move)
            try:
                # Trigger interrupt if we are out of time
                if self._is_time_up():
                    raise TimeoutError()

                # recursively evaluate
                value = -self._negamax(depth - 1, -beta, -alpha)
            finally:
                # undo move
                self.board.undo_action()

            # update best
            if value > best_value:
                best_value = value
                best_action = move

            alpha = max(alpha, value)
            if alpha >= beta:
                break # beta cutoff
        
        return best_action
    
    def _negamax(self, depth: int, alpha: float, beta: float) -> float:
        """
        Negamax with alpha-beta pruning.
        Returns the evaluation score from the perspective of the
        current player.
        """
        self.nodes_explored += 1

        # leaf node or depth limit
        if depth == 0 or self.board.game_over:
            return self._evaluate()

        value = float('-inf')

        for move in self._get_legal_moves_ordered():
            self.board.apply_action(move)
            try:
                # Trigger interrupt if we are out of time
                if self._is_time_up():
                    raise TimeoutError()
            
                value = max(value, -self._negamax(depth - 1, -beta, -alpha))
            finally:
                self.board.undo_action()

            alpha = max(alpha, value)
            if alpha >= beta:
                break

        return value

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
        Generate valid placement move during placement phase.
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
    
    def _get_any_legal_move(self) -> Action:
        """
        Fallback: return first legal move.
        """
        moves = self._get_legal_moves_ordered()
        return moves[0] if moves else None
    
    def _evaluate(self) -> float:
        """
        Evaluate the current board position from the perspective
        of the player whose turn it is (self.board.turn_color).
        
        Returns a score where:
            - positive = current player is winning
            - negative = current player is losing
            - zero = roughly equal position
        """

        # terminal states
        if self.board.game_over:
            winner = self.board.winner_color
            current_player = self.board.turn_color

            if winner == current_player:
                return 1000 # win
            elif winner is None:
                return 0 # draw
            else:
                return -1000 # loss
        
        score = 0.0
        my_color = self.board.turn_color
        opp_color = my_color.opponent

        # 1. MOBILITY BONUS
        # Reward having options, penalize being trapped
        my_moves = len(self._get_legal_moves_ordered())
        # Note: Calculating opponent moves here is expensive but very effective
        score += my_moves * 0.5
        for coord, cell in self.board._state.items():
            multiplier = 1 if cell.color == my_color else -1
        
            # 2. MATERIAL & POSITION
            # Height is power, but center control is only vital early on
            score += multiplier * cell.height * 10
        
            r, c = coord.r, coord.c
            if 2 <= r <= 5 and 2 <= c <= 5: # Expanded "Active" center
                score += multiplier * 2
            
            # 3. THREAT EVALUATION (Simple version)
            # If a stack is height 1, it's very vulnerable to being 'Eaten'
            if cell.height == 1:
                score -= multiplier * 4

        return score





    
    def _time_remaining(self, turn_time_limit: float) -> float:
        """
        Calculate remaining time for this agent in the current turn.
        """
        
        if self.start_time is None:
            return self.time_limit
        elapsed = time.time() - self.start_time
        return self.time_limit - elapsed
    
    def __str__(self) -> str:
        return f"NegamaxAgent({self._color.name})"
    







