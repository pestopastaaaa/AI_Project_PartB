# COMP30024 Artificial Intelligence, Semester 1 2026
# Project Part B: Human Agent

import sys
from referee_modified.game import PlayerColor, Coord, Direction, \
    Action, PlaceAction, MoveAction, EatAction, CascadeAction, Board

import sys
from referee_modified.game import PlayerColor, Action, PlaceAction, Coord, Board

class Agent:
    def __init__(self, color: PlayerColor, **kwargs):
        self.color = color
        self.board = Board()
        print(f"--- HUMAN AGENT READY ({color}) ---", file=sys.stderr)

    def action(self, **kwargs) -> Action:
        # 1. Print the board so you can see it
        print(f"\nBOARD FOR {self.color}:", file=sys.stderr)
        print(self.board.render(), file=sys.stderr)

        # 2. Manual Input
        direction_map = {
            "up": Direction.Up,
            "down": Direction.Down,
            "left": Direction.Left,
            "right": Direction.Right,
        }

        while True:
            print("TYPE MOVE (e.g. place 1 1 | move 2 3 up | cascade 4 4 left) AND HIT ENTER:", file=sys.stderr)
            line = sys.__stdin__.readline().strip()
            if not line:
                continue

            try:
                parts = line.split()
                cmd = parts[0].lower()
                if cmd == "place" and len(parts) == 3:
                    return PlaceAction(Coord(int(parts[1]), int(parts[2])))
                elif cmd == "move" and len(parts) == 4:
                    direction = direction_map.get(parts[3].lower())
                    if direction is None:
                        raise ValueError(f"Unknown direction: {parts[3]}")
                    return MoveAction(Coord(int(parts[1]), int(parts[2])), direction)
                elif cmd == "cascade" and len(parts) == 4:
                    direction = direction_map.get(parts[3].lower())
                    if direction is None:
                        raise ValueError(f"Unknown direction: {parts[3]}")
                    return CascadeAction(Coord(int(parts[1]), int(parts[2])), direction)
                else:
                    raise ValueError("Unknown or malformed command")
            except Exception as e:
                print(f"Bad input: {e}", file=sys.stderr)

    def update(self, color: PlayerColor, action: Action, **kwargs):
        self.board.apply_action(action)