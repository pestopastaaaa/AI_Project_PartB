# COMP30024 Artificial Intelligence, Semester 1 2026
# Project Part B: Greedy Eval Agent

import copy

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
    Greedy evaluation agent.

    Behaviour:
    - tries every legal action
    - applies it to a copied board
    - evaluates the resulting board using a static heuristic
    - does NOT consider the opponent's response

    This is probably the most useful greedy benchmark.
    """

    def __init__(self, color: PlayerColor, **referee: dict):
        self._color = color
        self.board = Board()

    def action(self, **referee: dict) -> Action:
        legal_actions = self._get_all_legal_moves()

        if not legal_actions:
            return None

        current_player = self.board.turn_color

        best_action = None
        best_score = float("-inf")

        for action in legal_actions:
            score = self._score_after_action(action, current_player)

            if score > best_score:
                best_score = score
                best_action = action

        return best_action

    def update(self, color: PlayerColor, action: Action, **referee: dict):
        self.board.apply_action(action)

    def _score_after_action(self, action: Action, current_player: PlayerColor) -> float:
        board_copy = copy.deepcopy(self.board)
        board_copy.apply_action(action)

        return self._evaluate_board(board_copy, current_player)

    def _evaluate_board(self, board: Board, current_player: PlayerColor) -> float:
        my_material = 0
        opp_material = 0

        my_stacks = 0
        opp_stacks = 0

        my_singletons = 0
        opp_singletons = 0

        my_center = 0
        opp_center = 0

        for coord, cell in board._state.items():
            if cell.is_empty:
                continue

            is_mine = cell.color == current_player
            multiplier = 1 if is_mine else -1

            if is_mine:
                my_material += cell.height
                my_stacks += 1
                if cell.height == 1:
                    my_singletons += 1
                if 2 <= coord.r <= 5 and 2 <= coord.c <= 5:
                    my_center += 1
            else:
                opp_material += cell.height
                opp_stacks += 1
                if cell.height == 1:
                    opp_singletons += 1
                if 2 <= coord.r <= 5 and 2 <= coord.c <= 5:
                    opp_center += 1

        score = 0.0

        score += (my_material - opp_material) * 10.0
        score += (my_stacks - opp_stacks) * 2.0
        score += (my_center - opp_center) * 1.5

        # Own singletons are vulnerable. Enemy singletons are targets.
        score -= my_singletons * 5.0
        score += opp_singletons * 5.0

        # Try to finish the opponent.
        if opp_stacks == 0:
            score += 10_000.0
        elif opp_stacks == 1:
            score += 30.0

        if my_stacks == 0:
            score -= 10_000.0

        return score

    def _get_all_legal_moves(self) -> list[Action]:
        if self.board.phase.value == 0:
            return self._get_placement_moves()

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

    def _get_placement_moves(self) -> list[Action]:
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