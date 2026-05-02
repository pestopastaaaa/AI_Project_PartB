# COMP30024 Artificial Intelligence, Semester 1 2026
# Project Part B: Game Playing Agent

import time 
import copy

from referee.game import PlayerColor, Coord, Direction, \
    Action, PlaceAction, MoveAction, EatAction, CascadeAction
from referee.game.board import Board
from referee.game.constants import BOARD_N 


class Agent:
    """
    This class is the "entry point" for your agent, providing an interface to
    respond to various Cascade game events.
    """

    def __init__(self, color: PlayerColor, **referee: dict):
        """
        This constructor method runs when the referee instantiates the agent.
        Any setup and/or precomputation should be done here.
        """

        # instantiate the board object to keep track of the game state
        self.board = Board()
        self._color = color
        self._turn_count = 0
        match color:
            case PlayerColor.RED:
                print("Testing: I am playing as RED (first player)")
            case PlayerColor.BLUE:
                print("Testing: I am playing as BLUE")
        


    def action(self, **referee: dict) -> Action:
        """
        This method is called by the referee each time it is the agent's turn
        to take an action. It must always return an action object.
        """

        start_time = time.time()
        total_time_left = referee.get("time_remaining", 180.0)
        time_limit = min(3.0, total_time_left * 0.05) - 0.1

        # PLACEMENT BYPASS 
        if self.board.phase.name == "PLACEMENT":
            return self._get_smart_placement_move()

        legal_actions = self.get_legal_actions(self.board, self._color)
        if not legal_actions:
            return None
        
        overall_best_action = legal_actions[0]
        
        # best action from the previous IDS depth 
        previous_best = None 
        
        current_depth = 1

        while True:

            # check if we have time for one more depth
            if time.time() - start_time > time_limit:
                break
            
            try:
                # call helper function to find best move for this specific depth
                best_action, best_score = self.find_best_at_depth(
                    current_depth, start_time, time_limit, legal_actions, previous_best
                )

                # if the search completed without a TimeoutError, save it
                overall_best_action = best_action
                previous_best = best_action

                # If you find a guaranteed win, stop searching deeper
                if best_score >= 10000:
                    break
                
                current_depth += 1
            
            except TimeoutError:
                # The minimax search inside find_best_at_depth hit the time limit
                break
        
        return overall_best_action



    
    #helper function that finds the best action at that depth 

    def find_best_at_depth(self, depth: int, start_time: float, limit: float, legal_actions: list[Action], previous_best: Action | None,
                          ) -> tuple[Action, float]:
        
        # Basic Move Ordering: Eat > Move > Place > Cascade
        # Pruning works best when strong moves are searched first

        def order_key(a: Action) -> int:
            if a == previous_best:
                return -1           # promote to front
            if isinstance(a, EatAction):
                return 0
            if isinstance(a, MoveAction):
                return 1
            if isinstance(a, PlaceAction):
                return 2
            return 3                # CascadeAction



        ordered_actions = sorted(legal_actions, key=order_key)

        
        
        best_score = float('-inf')
        best_action = ordered_actions[0]

        # Optimization: Sort legal_actions so the best move from the PREVIOUS 
        # iteration is checked first. This makes Alpha-Beta way faster
    
        for action in ordered_actions:
            self.board.apply_action(action)
            # Pass time constraints into the recursive calls
            try:
                score = self.minimax(depth - 1, False, float('-inf'), float('inf'), start_time, limit)

                if score > best_score:
                    best_score = score
                    best_action = action

            finally:
                self.board.undo_action()

        return best_action, best_score
            



    def evaluate_state(self, board_state: dict) -> float:
        """
        Evaluate the given board state and return a score representing how favorable
        the state is for the agent. A higher score should indicate a more favorable
        state for the agent, while a lower score should indicate a less favorable state.
        """

        score = 0.0

        # Loop through the entire 8x8 grid
        for r in range(BOARD_N):
            for c in range(BOARD_N):
                cell = board_state[Coord(r, c)] # Get the CellState object

                if not cell.is_stack:
                    continue

                # If the cell has a stack, calculate points
                
                multiplier = 1 if cell.color == self._color else -1

                # weight = 10 per token
                score += multiplier * cell.height * 10

                # centre control (squares 3,3 to 4,4)
                if r in [3, 4] and c in [3, 4]:
                    score += multiplier * 5
                    
                # outer edges
                elif r in [0, 7] or c in [0, 7]:
                    score -= 3 * multiplier
            
        # Use the board_state passed into the function
        # Ensure you handle the opponent's color correctly
        opp_color = PlayerColor.RED if self._color == PlayerColor.BLUE else PlayerColor.BLUE
        
        # Calculate mobility for both players

        my_moves = len(self.get_legal_actions(board_state, self._color))
        opp_moves = len(self.get_legal_actions(board_state, opp_color))
    
        # Add to the score
        score += (my_moves - opp_moves) * 0.5 
        return score
    
    def minimax(self, depth: int, maximizing_player: bool, alpha: float, beta: float, start_time: float, limit: float) -> float:
        """
        Recursive Minimax algorithm with Alpha-Beta pruning.
        """

        # Check time periodically[cite: 2]
        if time.time() - start_time >= limit:
            raise TimeoutError()


        # Base case: we reached the depth limit OR the game is naturally over
        if depth == 0 or self.board.game_over:
            return self.evaluate_state(self.board)

        # The board knows whose turn it currently is in the simulation
        current_color = self.board.turn_color
        legal_actions = self.get_legal_actions(self.board, current_color)

        # Fallback if no moves are available
        if not legal_actions:
            return self.evaluate_state(self.board)
        
        ordered_actions = sorted(legal_actions, key=lambda a:
            0 if isinstance(a, EatAction) else
            1 if isinstance(a, MoveAction) else
            2 if isinstance(a, PlaceAction) else 3)



        # 2. Move Ordering (Recommended for Alpha-Beta efficiency)
        # ordered_actions = self.order_moves(legal_actions, self.board)

        if current_color == self._color:
            max_eval = float('-inf')
            for action in ordered_actions:
                self.board.apply_action(action)
                try:
                    # Recursively call minimax for the next turn (opponent's turn)
                    score = self.minimax(depth - 1, False, alpha, beta, start_time, limit)
                finally:
                    self.board.undo_action()
                
                
                max_eval = max(max_eval, score)
                
                alpha = max(alpha, score)
                if beta <= alpha:
                    break # Alpha-Beta Pruning cut-off
                
                
            return max_eval
            
        else:
            min_eval = float('inf')
            for action in ordered_actions:
                self.board.apply_action(action)
                # Recursively call minimax for the next turn (your turn)
                try:
                    score = self.minimax(depth - 1, True, alpha, beta, start_time, limit)
                finally:
                    self.board.undo_action()
                
                
                min_eval = min(min_eval, score)
                
                beta = min(beta, score)
                if beta <= alpha:
                    break # Alpha-Beta Pruning cut-off
                

            return min_eval
    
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
                
        return best_move if best_move else self.get_legal_actions(self.board, self._color)[0] # fallback to any legal move if something goes wrong
    
    def get_legal_actions(self, board: Board, color: PlayerColor) -> list[Action]:
        """
        Generate and return a list of all legal actions for the given board state
        and player color.
        """
        legal_actions: list[Action] = []

        # Iterate over every cell on the 8x8 board
        for r in range(BOARD_N):
            for c in range(BOARD_N):
                coord = Coord(r, c)
                cell = board[coord]

                # --- PLACEMENT PHASE LOGIC ---
                if board.phase.name == "PLACEMENT":
                    if cell.is_empty:
                    # turn_count == 0 is ONLY the very first move of the whole game.
                    # Everything after must not be adjacent to an opponent.
                        if board.turn_count == 0:
                            legal_actions.append(PlaceAction(coord))
                        elif not board._is_adjacent_to_opponent(coord):
                            legal_actions.append(PlaceAction(coord))

                # --- PLAY PHASE LOGIC ---
                else: # This 'else' now correctly pairs with 'if board.phase.name == "PLACEMENT"'

                    if cell.color != color:
                        continue
                    # We can only generate moves for our own pieces
                        
                    for direction in (Direction.Up, Direction.Down, Direction.Left, Direction.Right):
                        # 1. MOVE & EAT actions (require destination bounds check)
                        dest_r = coord.r + direction.r
                        dest_c = coord.c + direction.c

                        if 0 <= dest_r < BOARD_N and 0 <= dest_c < BOARD_N:
                            dest_coord = Coord(dest_r, dest_c)
                            dest_cell = board[dest_coord]

                            # MOVE: Destination must be empty or friendly
                            if dest_cell.is_empty or dest_cell.color == color:
                                legal_actions.append(MoveAction(coord, direction))
                                
                            # EAT: Destination is enemy AND our height >= theirs
                            elif dest_cell.color != color and cell.height >= dest_cell.height:
                                legal_actions.append(EatAction(coord, direction))

                        # 2. CASCADE action (Requires stack height >= 2)
                        if cell.height >= 2:
                            legal_actions.append(CascadeAction(coord, direction))

        return legal_actions



    def update(self, color: PlayerColor, action: Action, **referee: dict):
        """
        This method is called by the referee after a player has taken their
        turn. You should use it to update the agent's internal game state.
        """

        
        try:
            self.board.apply_action(action)
        except Exception as e:
            print(f"CRITICAL DESYNC: {e}")

        if color == self._color:
            self._turn_count += 1

        # There are four possible action types: PLACE, MOVE, EAT, and CASCADE.
        # Below we check which type of action was played and print out the
        # details of the action for demonstration purposes. You should replace
        # this with your own logic to update your agent's internal game state.
        match action:
            case PlaceAction(coord):
                print(f"Testing: {color} played PLACE action at {coord}")
            case MoveAction(coord, direction):
                print(f"Testing: {color} played MOVE action:")
                print(f"  Coord: {coord}")
                print(f"  Direction: {direction}")
            case EatAction(coord, direction):
                print(f"Testing: {color} played EAT action:")
                print(f"  Coord: {coord}")
                print(f"  Direction: {direction}")
            case CascadeAction(coord, direction):
                print(f"Testing: {color} played CASCADE action:")
                print(f"  Coord: {coord}")
                print(f"  Direction: {direction}")
            case _:
                raise ValueError(f"Unknown action type: {action}")
