from referee.game import PlayerColor, Coord, Direction, \
    Action, PlaceAction, MoveAction, EatAction, CascadeAction
from referee.game.constants import BOARD_N, PLACEMENT_TURNS, MAX_TURNS, INITIAL_STACK_HEIGHT
from referee.game.coord import CARDINAL_DIRECTIONS 

class BitboardState:
    """
    A representation of the game state using bitboards.
    Bit 0 is (0,0), Bit 1 is (0,1), ..., Bit 63 is (7,7).
    """
    __slots__ = ['red_bits', 'blue_bits', 'heights']

    def __init__(self, red_bits: int, blue_bits: int, heights: tuple):
        self.red_bits = red_bits
        self.blue_bits = blue_bits
        self.heights = heights
    
    @classmethod
    def from_referee_board(cls, referee_board):
        
        # Bridge from the referee's Dictionary-based board to our Bitboard.
        # Usage: state = BitboardState.from_referee_board(referee_match_state)
        
        red_bits = 0
        blue_bits = 0
        h_list = [0] * (BOARD_N * BOARD_N)

        # accessing internal _state of the referee's Board class
        for coord, cell in referee_board.items():
            if cell.is_empty:
                continue

            idx = coord.r * BOARD_N + coord.c
            if cell.color == PlayerColor.RED:
                red_bits |= (1 << idx)
            else:
                blue_bits |= (1 << idx)
            h_list[idx] = cell.height
        
        return cls(red_bits, blue_bits, tuple(h_list))
    
    def get_hash(self):
        # Used for the Transposition Table key.
        
        return (self.red_bits, self.blue_bits, self.heights)

    def generate_legal_states(self, is_red_turn: bool):
        """
        Generates (Action, BitboardState) pairs for all legal moves.
        This is where your logic from Part A is integrated.
        """
        my_bits = self.red_bits if is_red_turn else self.blue_bits
        opp_bits = self.blue_bits if is_red_turn else self.red_bits
        all_occupied = my_bits | opp_bits

        # Iterate through every bit that is '1' in my_bits
        temp_bits = my_bits
        while temp_bits:
            # Get index of the lowest set bit
            idx = (temp_bits & -temp_bits).bit_length() - 1
            r, c = divmod(idx, BOARD_N)
            curr_coord = Coord(r, c)
            curr_height = self.heights[idx]

            # 1. MOVE & EAT Logic
            for direction in CARDINAL_DIRECTIONS:
                # Direction objects in the referee code have .r and .c attributes
                nr, nc = r + direction.r, c + direction.c

                if 0 <= nr < BOARD_N and 0 <= nc < BOARD_N:
                    n_idx = nr * BOARD_N + nc
                    target_mask = (1 << n_idx)
                    
                    # MOVE (to empty or friendly)
                    if not (opp_bits & target_mask):
                        yield (MoveAction(curr_coord, direction), 
                               self._apply_move(idx, n_idx, is_red_turn))
                    
                    # EAT (to enemy and height >= target)
                    elif (opp_bits & target_mask) and curr_height >= self.heights[n_idx]:
                        yield (EatAction(curr_coord, direction), 
                               self._apply_move(idx, n_idx, is_red_turn))

            # 2. CASCADE Logic
            if curr_height >= 2:
                for direction in CARDINAL_DIRECTIONS:
                    yield (CascadeAction(curr_coord, direction), 
                           self._apply_cascade(idx, direction, is_red_turn))

            # Clear the bit we just processed to move to the next one
            temp_bits &= (temp_bits - 1)
        
    def _apply_move(self, src_idx, dst_idx, is_red_turn):
        """Returns a NEW BitboardState after a Move or Eat."""
        new_h = list(self.heights)
        src_mask = (1 << src_idx)
        dst_mask = (1 << dst_idx)
        
        # New heights logic
        moving_height = new_h[src_idx]
        target_height = new_h[dst_idx]
        new_h[src_idx] = 0
        new_h[dst_idx] = moving_height + target_height # Works for Move, Eat, and Merge

        if is_red_turn:
            new_red = (self.red_bits ^ src_mask) | dst_mask
            new_blue = self.blue_bits & ~dst_mask # Clear blue if it was eaten
            return BitboardState(new_red, new_blue, tuple(new_h))
        else:
            new_blue = (self.blue_bits ^ src_mask) | dst_mask
            new_red = self.red_bits & ~dst_mask # Clear red if it was eaten
            return BitboardState(new_red, new_blue, tuple(new_h))
    
    def _apply_cascade(self, src_idx, direction, is_red_turn):
        """
        Returns a NEW BitboardState after a Cascade.
        Note: This is a recursive-style push simulation.
        """
        h_list = list(self.heights)
        r_bits = self.red_bits
        b_bits = self.blue_bits
        
        height = h_list[src_idx]
        dr, dc = direction.r, direction.c
        r, c = divmod(src_idx, BOARD_N)
        
        # Remove the cascading stack
        h_list[src_idx] = 0
        if is_red_turn: r_bits &= ~(1 << src_idx)
        else: b_bits &= ~(1 << src_idx)

        # Distribute tokens
        for i in range(1, height + 1):
            tr, tc = r + (dr * i), c + (dc * i)
            if 0 <= tr < BOARD_N and 0 <= tc < BOARD_N:
                t_idx = tr * BOARD_N + tc
                
                # If stack exists, push it
                if h_list[t_idx] > 0:
                    r_bits, b_bits, h_list = self._bit_push(t_idx, direction, r_bits, b_bits, h_list)
                
                # Place the single token
                h_list[t_idx] = 1
                if is_red_turn: r_bits |= (1 << t_idx)
                else: b_bits |= (1 << t_idx)
                    
        return BitboardState(r_bits, b_bits, tuple(h_list))
    
    def is_terminal(self, is_red_turn: bool) -> bool:
        """
        Returns True if the game is over for the current player.
        """
        # Condition 1: No pieces left
        if self.red_bits == 0:
            return PlayerColor.BLUE
        if self.blue_bits == 0:
            return PlayerColor.RED
        
        # Condition 2: No legal moves (Trapped)
        # see if at least one move exists
        for _ in self.generate_legal_states(is_red_turn):
            return False # Found a move, not terminal
            
        return True # No moves found
    
    def _bit_push(self, idx, direction, r_bits, b_bits, h_list):
        """Internal helper to push stacks bitwise."""
        curr_h = h_list[idx]
        curr_mask = (1 << idx)
        is_red = bool(r_bits & curr_mask)
        
        # Clear current
        h_list[idx] = 0
        r_bits &= ~curr_mask
        b_bits &= ~curr_mask
        
        tr, tc = (idx // BOARD_N) + direction.r, (idx % BOARD_N) + direction.c
        
        if 0 <= tr < BOARD_N and 0 <= tc < BOARD_N:
            t_idx = tr * BOARD_N + tc
            # Recursive push if target occupied
            if h_list[t_idx] > 0:
                r_bits, b_bits, h_list = self._bit_push(t_idx, direction, r_bits, b_bits, h_list)
            
            # Move stack to new spot
            h_list[t_idx] = curr_h
            if is_red: r_bits |= (1 << t_idx)
            else: b_bits |= (1 << t_idx)
            
        return r_bits, b_bits, h_list





