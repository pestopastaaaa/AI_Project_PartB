# COMP30024 Artificial Intelligence, Semester 1 2026
# Project Part B: Human Agent

import sys
from referee.game import PlayerColor, Coord, Direction, \
    Action, PlaceAction, MoveAction, EatAction, CascadeAction, Board

import sys
from referee.game import PlayerColor, Action, PlaceAction, Coord, Board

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
        while True:
            print("TYPE MOVE (e.g. place 1 1) AND HIT ENTER:", file=sys.stderr)
            line = sys.__stdin__.readline().strip()
            if not line: continue
            
            try:
                parts = line.split()
                if parts[0] == "place":
                    return PlaceAction(Coord(int(parts[1]), int(parts[2])))
            except Exception as e:
                print(f"Bad input: {e}", file=sys.stderr)

    def update(self, color: PlayerColor, action: Action, **kwargs):
        self.board.apply_action(action)