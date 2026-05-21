# COMP30024 Artificial Intelligence, Semester 1 2026
# Project Part B: Weighted Random Capture Agent

import random

from referee_modified.game import (
    PlayerColor,
    Action,
    Board,
    Coord,
    PlaceAction,
    MoveAction,
    EatAction,
    CascadeAction,
)

from referee_modified.game.constants import BOARD_N
from referee_modified.game.coord import CARDINAL_DIRECTIONS


class Agent:
    """
    Weighted random agent.

    Behaviour:
    - placement: random legal placement
    - play phase:
        mostly prefers EatAction
        sometimes chooses CascadeAction
        rarely chooses MoveAction

    This is useful because the spec says some benchmark opponents may use
    weighted random distributions rather than pure random moves.
    """

    def __init__(self, color: PlayerColor, **referee: dict):
        self._color = color
        self.board = Board()

    def action(self, **referee: dict) -> Action:
        placements, eats, cascades, moves = self._get_grouped_legal_moves()

        if placements:
            return random.choice(placements)

        all_actions = eats + cascades + moves
        if not all_actions:
            return None

        weighted_actions = []

        # Strongly favour captures.
        weighted_actions.extend(eats * 8)

        # Cascades are tactical but not always safe.
        weighted_actions.extend(cascades * 3)

        # Normal moves still possible.
        weighted_actions.extend(moves * 1)

        return random.choice(weighted_actions)

    def update(self, color: PlayerColor, action: Action, **referee: dict):
        self.board.apply_action(action)

    def _get_grouped_legal_moves(self):
        placements = []
        eats = []
        cascades = []
        moves = []

        if self.board.phase.value == 0:
            for r in range(BOARD_N):
                for c in range(BOARD_N):
                    coord = Coord(r, c)
                    if self.board._cell_empty(coord):
                        if (
                            self.board.turn_count == 0
                            or not self.board._is_adjacent_to_opponent(coord)
                        ):
                            placements.append(PlaceAction(coord))

            return placements, eats, cascades, moves

        current_player = self.board.turn_color

        for coord, cell in self.board._state.items():
            if cell.color != current_player:
                continue

            for direction in CARDINAL_DIRECTIONS:
                try:
                    dest = coord + direction
                    dest_cell = self.board._state[dest]
                except (ValueError, KeyError):
                    continue

                if (
                    dest_cell.color == current_player.opponent
                    and cell.height >= dest_cell.height
                ):
                    eats.append(EatAction(coord, direction))

                elif dest_cell.is_empty or dest_cell.color == current_player:
                    moves.append(MoveAction(coord, direction))

            if cell.height >= 2:
                for direction in CARDINAL_DIRECTIONS:
                    cascades.append(CascadeAction(coord, direction))

        return placements, eats, cascades, moves