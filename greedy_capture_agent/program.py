# COMP30024 Artificial Intelligence, Semester 1 2026
# Project Part B: Greedy Capture Agent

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
    Greedy capture agent.

    Behaviour:
    - chooses the capture that eats the tallest enemy stack
    - otherwise chooses randomly

    This is a simple greedy benchmark.
    """

    def __init__(self, color: PlayerColor, **referee: dict):
        self._color = color
        self.board = Board()

    def action(self, **referee: dict) -> Action:
        legal_actions = self._get_all_legal_moves()

        if not legal_actions:
            return None

        if self.board.phase.value == 0:
            return self._choose_central_placement(legal_actions)

        best_action = None
        best_score = float("-inf")

        for action in legal_actions:
            score = self._capture_score(action)

            if score > best_score:
                best_score = score
                best_action = action

        if best_score > 0:
            return best_action

        return random.choice(legal_actions)

    def update(self, color: PlayerColor, action: Action, **referee: dict):
        self.board.apply_action(action)

    def _capture_score(self, action: Action) -> float:
        if not isinstance(action, EatAction):
            return 0.0

        dest = action.coord + action.direction
        target = self.board._state[dest]

        return float(target.height)

    def _choose_central_placement(self, legal_actions: list[Action]) -> Action:
        def score(action: Action):
            if not isinstance(action, PlaceAction):
                return 0
            r, c = action.coord.r, action.coord.c
            return -min(
                abs(r - 3) + abs(c - 3),
                abs(r - 3) + abs(c - 4),
                abs(r - 4) + abs(c - 3),
                abs(r - 4) + abs(c - 4),
            )

        return max(legal_actions, key=score)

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