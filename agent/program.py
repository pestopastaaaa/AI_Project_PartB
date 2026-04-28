# COMP30024 Artificial Intelligence, Semester 1 2026
# Project Part B: Game Playing Agent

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
        self.board = Board(initial_player=PlayerColor.RED)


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

        legal_actions = self.get_legal_actions(self.board, self._color)

        best_action = None
        best_score = float('-inf')

        SEARCH_DEPTH = 3 # You can adjust this value to increase/decrease the depth of the Minimax search

        # Fallback in case we somehow don't find a good move
        if legal_actions:
            best_action = legal_actions[0]

        for action in legal_actions:
            # 1. Simulate the action (this temporarily changes self.board!)
            self.board.apply_action(action)

            # 2. call minimax to evaluate the resulting board state after this action
            # since we just made a move, the opponent will be the next to play, so maximizing_player=False
            score = self.minimax(SEARCH_DEPTH - 1, False, float('-inf'), float('inf'))

            # 3. Undo the action to return the board to its real state
            self.board.undo_action()

            if score > best_score:
                best_score = score
                best_action = action 
        
        return best_action
            



    def evaluate_state(self, board_state: dict) -> float:
        """
        Evaluate the given board state and return a score representing how favorable
        the state is for the agent. A higher score should indicate a more favorable
        state for the agent, while a lower score should indicate a less favorable state.
        """

        score = 0

        # Loop through the entire 8x8 grid
        for r in range(BOARD_N):
            for c in range(BOARD_N):
                coord = Coord(r, c)
                cell = board_state[coord] # Get the CellState object

                # If the cell has a stack, calculate points
                if cell.is_stack:
                    multiplier = 1 if cell.color == self._color else -1

                    # weight = 10 per token
                    score += multiplier * cell.height * 10

                    # centre control (squares 3,3 to 4,4)
                    if r in [3, 4] and c in [3, 4]:
                        score += multiplier * 5
                    
                    # outer edges
                    elif r in [0, 7] or c in [0, 7]:
                        score -= 3 * multiplier
        
        return score
    
    def minimax(self, depth: int, maximizing_player: bool, alpha: float, beta: float) -> float:
        """
        Recursive Minimax algorithm with Alpha-Beta pruning.
        """
        # Base case: we reached the depth limit OR the game is naturally over
        if depth == 0 or self.board.game_over:
            return self.evaluate_state(self.board)

        # The board knows whose turn it currently is in the simulation
        current_color = self.board.turn_color
        legal_actions = self.get_legal_actions(self.board, current_color)

        # Fallback if no moves are available
        if not legal_actions:
            return self.evaluate_state(self.board)

        if maximizing_player:
            max_eval = float('-inf')
            for action in legal_actions:
                self.board.apply_action(action)
                # Recursively call minimax for the next turn (opponent's turn)
                eval_score = self.minimax(depth - 1, False, alpha, beta)
                self.board.undo_action()
                
                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break # Alpha-Beta Pruning cut-off
            return max_eval
            
        else:
            min_eval = float('inf')
            for action in legal_actions:
                self.board.apply_action(action)
                # Recursively call minimax for the next turn (your turn)
                eval_score = self.minimax(depth - 1, True, alpha, beta)
                self.board.undo_action()
                
                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break # Alpha-Beta Pruning cut-off
            return min_eval
    

    
    def get_legal_actions(self, board: Board, color: PlayerColor) -> list[Action]:
        """
        Generate and return a list of all legal actions for the given board state
        and player color.
        """
        legal_actions = []

        # Iterate over every cell on the 8x8 board
        for r in range(BOARD_N):
            for c in range(BOARD_N):
                coord = Coord(r, c)
                cell = board[coord] # This gets the CellState object

                # ==========================
                # PLACEMENT PHASE LOGIC
                # ==========================
                if board.phase.name == "PLACEMENT":
                    if cell.is_empty:
                        # After the very first placement, we cannot place adjacent to an enemy
                        if board.turn_count > 0:
                            # Temporarily set the board's turn color to check adjacency safely
                            original_color = board.turn_color
                            board.set_turn_color(color)
                            is_adjacent = board._is_adjacent_to_opponent(coord)
                            board.set_turn_color(original_color)

                            if not is_adjacent:
                                legal_actions.append(PlaceAction(coord))
                        else:
                            # Very first turn, place anywhere empty
                            legal_actions.append(PlaceAction(coord))
                
                # ==========================
                # PLAY PHASE LOGIC
                # ==========================
                else:
                    # We can only generate moves for our own pieces
                    if cell.color == color:
                        # Check all 4 cardinal directions
                        directions = [Direction.Up, Direction.Down, Direction.Left, Direction.Right]
                        
                        for direction in directions:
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
                            # Cascade doesn't care about destination bounds initially
                            if cell.height >= 2:
                                legal_actions.append(CascadeAction(coord, direction))

        return legal_actions



    def update(self, color: PlayerColor, action: Action, **referee: dict):
        """
        This method is called by the referee after a player has taken their
        turn. You should use it to update the agent's internal game state.
        """
        if color == self._color:
            self._turn_count += 1
        
        self.board.apply_action(action)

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
