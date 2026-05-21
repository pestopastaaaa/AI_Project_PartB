# COMP30024 Artificial Intelligence, Semester 1 2026
# Project Part B: Fixed-depth Minimax Agent

import copy
import time
import random

from referee_modified.game import (
    PlayerColor,
    Coord,
    Direction,
    Action,
    PlaceAction,
    MoveAction,
    EatAction,
    CascadeAction,
)

from referee_modified.game.board import Board
from referee_modified.game.constants import BOARD_N


FIXED_DEPTH = 3
# Change this to 2 or 3 for stronger benchmark agents.


class Agent:
    """
    Fixed-depth minimax benchmark agent.

    This is intentionally simpler/slower than your negamax agent.
    It is useful as an adversarial benchmark opponent.
    """

    def __init__(self, color: PlayerColor, **referee: dict):
        self.rng = random.Random(1337)

        self.board = Board()
        self._color = color

        self.start_time = 0.0
        self.time_limit = 0.0

    def action(self, **referee: dict) -> Action:
        self.start_time = time.time()

        total_time_left = referee.get("time_remaining", 180.0)
        self.time_limit = max(0.05, min(3.0, total_time_left * 0.05) - 0.1)

        # Neutral/random placement benchmark
        if self.board.phase.name == "PLACEMENT":
            legal_actions = self._get_placement_moves()
            if not legal_actions:
                return None
            return self.rng.choice(legal_actions)

        current_color = self.board.turn_color
        legal_actions = self.get_legal_actions(self.board, current_color)

        if not legal_actions:
            return None

        ordered_actions = self._order_actions(legal_actions)

        # Always have a legal fallback so timeout never crashes the agent
        best_action = ordered_actions[0]
        best_score = float("-inf")

        alpha = float("-inf")
        beta = float("inf")

        for action in ordered_actions:
            if self._time_up():
                break

            self.board.apply_action(action)

            try:
                score = self.minimax(
                    FIXED_DEPTH - 1,
                    alpha,
                    beta,
                )
            except TimeoutError:
                self.board.undo_action()
                break
            else:
                self.board.undo_action()

            if score > best_score:
                best_score = score
                best_action = action

            alpha = max(alpha, best_score)

        return best_action

    def minimax(self, depth: int, alpha: float, beta: float) -> float:
        if self._time_up():
            raise TimeoutError()

        if depth == 0 or self.board.game_over:
            return self.evaluate_state(self.board)

        current_color = self.board.turn_color
        legal_actions = self.get_legal_actions(self.board, current_color)

        if not legal_actions:
            return self.evaluate_state(self.board)

        ordered_actions = self._order_actions(legal_actions)

        if current_color == self._color:
            best = float("-inf")

            for action in ordered_actions:
                if self._time_up():
                    raise TimeoutError()

                self.board.apply_action(action)

                try:
                    score = self.minimax(depth - 1, alpha, beta)
                finally:
                    self.board.undo_action()

                best = max(best, score)
                alpha = max(alpha, score)

                if alpha >= beta:
                    break

            return best

        else:
            best = float("inf")

            for action in ordered_actions:
                if self._time_up():
                    raise TimeoutError()

                self.board.apply_action(action)

                try:
                    score = self.minimax(depth - 1, alpha, beta)
                finally:
                    self.board.undo_action()

                best = min(best, score)
                beta = min(beta, score)

                if alpha >= beta:
                    break

            return best

    def evaluate_state(self, board: Board) -> float:
        """
        Static evaluation from this minimax agent's perspective.
        """

        score = 0.0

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

            is_mine = cell.color == self._color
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

        score += (my_material - opp_material) * 10.0
        score += (my_stacks - opp_stacks) * 2.0
        score += (my_center - opp_center) * 2.0

        # Own singletons are vulnerable; enemy singletons are targets.
        score -= my_singletons * 5.0
        score += opp_singletons * 5.0

        # Slight mobility term.
        my_moves = len(self.get_legal_actions(board, self._color))
        opp_moves = len(self.get_legal_actions(board, self._color.opponent))
        score += (my_moves - opp_moves) * 0.5

        # Terminal-ish safety.
        if opp_stacks == 0:
            score += 10_000.0

        if my_stacks == 0:
            score -= 10_000.0

        return score

    def _order_actions(self, actions: list[Action]) -> list[Action]:
        def key(action: Action):
            if isinstance(action, EatAction):
                return 0
            if isinstance(action, MoveAction):
                return 1
            if isinstance(action, CascadeAction):
                return 2
            if isinstance(action, PlaceAction):
                return 3
            return 4

        return sorted(actions, key=key)

    def _time_up(self) -> bool:
        return (time.time() - self.start_time) >= self.time_limit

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

    def get_legal_actions(self, board: Board, color: PlayerColor) -> list[Action]:
        legal_actions: list[Action] = []

        if board.phase.name == "PLACEMENT":
            for r in range(BOARD_N):
                for c in range(BOARD_N):
                    coord = Coord(r, c)
                    cell = board[coord]

                    if not cell.is_empty:
                        continue

                    if (
                        board.turn_count == 0
                        or not board._is_adjacent_to_opponent(coord)
                    ):
                        legal_actions.append(PlaceAction(coord))

            return legal_actions

        for r in range(BOARD_N):
            for c in range(BOARD_N):
                coord = Coord(r, c)
                cell = board[coord]

                if cell.color != color:
                    continue

                for direction in (
                    Direction.Up,
                    Direction.Down,
                    Direction.Left,
                    Direction.Right,
                ):
                    dest_r = coord.r + direction.r
                    dest_c = coord.c + direction.c

                    if 0 <= dest_r < BOARD_N and 0 <= dest_c < BOARD_N:
                        dest_coord = Coord(dest_r, dest_c)
                        dest_cell = board[dest_coord]

                        if dest_cell.is_empty or dest_cell.color == color:
                            legal_actions.append(MoveAction(coord, direction))

                        elif (
                            dest_cell.color != color
                            and cell.height >= dest_cell.height
                        ):
                            legal_actions.append(EatAction(coord, direction))

                    if cell.height >= 2:
                        legal_actions.append(CascadeAction(coord, direction))

        return legal_actions

    def update(self, color: PlayerColor, action: Action, **referee: dict):
        self.board.apply_action(action)

    def __str__(self):
        return f"FixedDepthMinimaxAgent(depth={FIXED_DEPTH}, color={self._color.name})"