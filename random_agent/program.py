# COMP30024 Artificial Intelligence, Semester 1 2026
# Project Part B: Random Agent

import random
from referee_modified.game import PlayerColor, Action, Board

class Agent:
    def __init__(self, color: PlayerColor, **referee: dict):
        self._color = color
        self.board = Board()

    def action(self, **referee: dict) -> Action:
        """Pick a random move from all available legal moves."""
        # Use the logic from your negamax move generator
        moves = self._get_all_legal_moves()
        
        if not moves:
            return None
            
        return random.choice(moves)

    def update(self, color: PlayerColor, action: Action, **referee: dict):
        self.board.apply_action(action)

    def _get_all_legal_moves(self) -> list[Action]:
        """
        Modified version of your negamax generator to return 
        all moves without prioritization for true randomness.
        """
        # Note: Board internally handles phase transitions
        if self.board.phase.value == 0: # Placement
            moves = []
            from referee_modified.game.constants import BOARD_N
            from referee_modified.game import Coord, PlaceAction
            for r in range(BOARD_N):
                for c in range(BOARD_N):
                    coord = Coord(r, c)
                    if self.board._cell_empty(coord):
                        if self.board.turn_count == 0 or not self.board._is_adjacent_to_opponent(coord):
                            moves.append(PlaceAction(coord))
            return moves
        
        # In Play Phase, board.get_legal_actions() is usually available 
        # but we can use your logic:
        from referee_modified.game.coord import CARDINAL_DIRECTIONS
        from referee_modified.game import EatAction, MoveAction, CascadeAction
        
        all_moves = []
        current_player = self.board.turn_color
        
        for coord, cell in self.board._state.items():
            if cell.color != current_player:
                continue

            for direction in CARDINAL_DIRECTIONS:
                try: 
                    dest = coord + direction
                    dest_cell = self.board._state[dest]
                    if dest_cell.color == current_player.opponent and cell.height >= dest_cell.height:
                        all_moves.append(EatAction(coord, direction))
                    elif dest_cell.is_empty or dest_cell.color == current_player:
                        all_moves.append(MoveAction(coord, direction))
                except (ValueError, KeyError):
                    continue
            
            if cell.height >= 2:
                for direction in CARDINAL_DIRECTIONS:
                    all_moves.append(CascadeAction(coord, direction))
        
        return all_moves