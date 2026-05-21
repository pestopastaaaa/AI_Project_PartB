# COMP30024 Artificial Intelligence, Semester 1 2026
# Project Part B: Weighted Random Tactical Agent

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
    Tactical weighted random agent.

    Behaviour:
    - random legal placement
    - prefers eating taller enemy stacks
    - sometimes cascades
    - sometimes moves

    This is a stronger weighted-random style opponent than pure random.
    """

    def __init__(self, color: PlayerColor, **referee: dict):
        self._color = color
        self.board = Board()

    def action(self, **referee: dict) -> Action:
        legal_actions = self._get_all_legal_moves()

        if not legal_actions:
            return None

        if self.board.phase.value == 0:
            return random.choice(legal_actions)

        weights = []

        for action in legal_actions:
            weight = self._action_weight(action)
            weights.append(weight)

        return random.choices(legal_actions, weights=weights, k=1)[0]

    def update(self, color: PlayerColor, action: Action, **referee: dict):
        self.board.apply_action(action)

    def _action_weight(self, action: Action) -> float:
        if isinstance(action, EatAction):
            origin = action.coord
            direction = action.direction
            dest = origin + direction

            target_height = self.board._state[dest].height

            # Eating bigger stacks is more attractive.
            return 10.0 + target_height * 8.0

        if isinstance(action, CascadeAction):
            origin = action.coord
            height = self.board._state[origin].height

            # Bigger cascades are interesting, but not always best.
            return 3.0 + height * 1.5

        if isinstance(action, MoveAction):
            return 1.0

        if isinstance(action, PlaceAction):
            return 1.0

        return 1.0

    def _get_all_legal_moves(self) -> list[Action]:
        if self.board.phase.value == 0:
            moves = []

            for r in range(BOARD_N):
                for c in range(BOARD_N):
                    coord = Coord(r, c)

                    if not self.board._cell_empty(coord):
                        continue

                    if (
                        self.board.turn_count == 0
                        or not self.board._is_adjacent_to_opponent(coord)
                    ):
                        moves.append(PlaceAction(coord))

            return moves

        all_moves = []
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
                    all_moves.append(EatAction(coord, direction))

                elif dest_cell.is_empty or dest_cell.color == current_player:
                    all_moves.append(MoveAction(coord, direction))

            if cell.height >= 2:
                for direction in CARDINAL_DIRECTIONS:
                    all_moves.append(CascadeAction(coord, direction))

        return all_moves