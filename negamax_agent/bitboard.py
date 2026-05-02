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

        # bitboard.py

    def generate_legal_states(self, is_red_turn, current_hash=None, zobrist_table=None, zobrist_red_turn=None):
        """
        Generates (Action, NewState, NewHash).
        Works for both the search (with hash) and evaluation (without hash).
        """
        my_bits = self.red_bits if is_red_turn else self.blue_bits
        opp_bits = self.blue_bits if is_red_turn else self.red_bits

        # Check if we should perform incremental hashing
        do_hashing = (current_hash is not None and 
                    zobrist_table is not None and 
                    zobrist_red_turn is not None)
        
        if do_hashing:
            base_hash = current_hash ^ zobrist_red_turn
            my_color = PlayerColor.RED if is_red_turn else PlayerColor.BLUE
            opp_color = my_color.opponent

        temp_bits = my_bits
        while temp_bits:
            idx = (temp_bits & -temp_bits).bit_length() - 1
            r, c = divmod(idx, 8)
            curr_coord = Coord(r, c)
            h_from = self.heights[idx]

            for direction in CARDINAL_DIRECTIONS:
                nr, nc = r + direction.r, c + direction.c
                if 0 <= nr < 8 and 0 <= nc < 8:
                    n_idx = nr * 8 + nc
                    target_mask = (1 << n_idx)
                
                    # VALID MOVE OR EAT
                    if not (opp_bits & target_mask) or h_from >= self.heights[n_idx]:
                        new_state = self._apply_move(idx, n_idx, is_red_turn)
                    
                        new_h = None
                        if do_hashing:
                            new_h = base_hash
                            # remove piece from old square
                            new_h ^= zobrist_table[(idx, my_color, h_from)]
                            # if eat, remove opponent piece
                            if opp_bits & target_mask:
                                new_h ^= zobrist_table[(n_idx, opp_color, self.heights[n_idx])]
                            # if merge, remove your existing piece before adding the combined stack
                            elif my_bits & target_mask:
                                new_h ^= zobrist_table[(n_idx, my_color, self.heights[n_idx])]
                            # add piece to new square
                            new_h ^= zobrist_table[(n_idx, my_color, new_state.heights[n_idx])]
                    
                        action = MoveAction(curr_coord, direction) if not (opp_bits & target_mask) else EatAction(curr_coord, direction)
                        yield (action, new_state, new_h)

            # CASCADE Logic
            if h_from >= 2:
                for direction in CARDINAL_DIRECTIONS:
                    new_state = self._apply_cascade(idx, direction, is_red_turn)
                    # Cascades are too complex for simple XORing, 
                    # signal the Agent to re-calculate from scratch.
                    yield (CascadeAction(curr_coord, direction), new_state, None)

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





