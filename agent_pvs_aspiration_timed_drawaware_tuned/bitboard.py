from referee_modified.game import PlayerColor, Coord, Direction, \
    Action, PlaceAction, MoveAction, EatAction, CascadeAction
from referee_modified.game.constants import BOARD_N, PLACEMENT_TURNS, MAX_TURNS, INITIAL_STACK_HEIGHT
from referee_modified.game.coord import CARDINAL_DIRECTIONS 

class BitboardState:
    """
    A compact bitboard representation of the game state for efficient search.
    
    Layout: Board squares 0-63 map to bitboard positions 0-63
    - Bit 0 = square (0,0), Bit 1 = square (0,1), ..., Bit 63 = square (7,7)
    - Bit value 1 = piece present, 0 = empty
    - Heights stored separately as a tuple for O(1) access
    
    Benefits:
    - Bit operations (|, &, ^, <<, >>) are very fast (CPU-native)
    - Zobrist hashing uses XOR for incremental updates instead of recalculation
    - Compact memory footprint (much smaller than dict representation)
    - Ideal for minimax search with transposition tables
    
    Attributes:
        red_bits: 64-bit integer with bit set for each red piece location
        blue_bits: 64-bit integer with bit set for each blue piece location
        heights: Tuple of 64 integers representing stack heights at each square (0 = empty)
    """
    __slots__ = ['red_bits', 'blue_bits', 'heights']

    def __init__(self, red_bits: int, blue_bits: int, heights: tuple):
        self.red_bits = red_bits
        self.blue_bits = blue_bits
        self.heights = heights
    
    @classmethod
    def from_referee_board(cls, referee_board):
        """
        Convert referee's dictionary-based board representation to bitboard.
        Called once per turn to initialize the search tree.
        
        Args:
            referee_board: Dict-like mapping Coord -> Cell from referee Board
            
        Returns:
            BitboardState object ready for minimax search
        """
        red_bits = 0
        blue_bits = 0
        h_list = [0] * (BOARD_N * BOARD_N)

        # Convert each coordinate + cell into bit and height representations
        for coord, cell in referee_board.items():
            if cell.is_empty:
                continue

            # Map 2D coordinate to 1D array index (row-major: r * BOARD_N + c)
            idx = coord.r * BOARD_N + coord.c
            if cell.color == PlayerColor.RED:
                red_bits |= (1 << idx)  # Set bit for red piece presence
            else:
                blue_bits |= (1 << idx)  # Set bit for blue piece presence
            h_list[idx] = cell.height  # Store stack height at this square
        
        return cls(red_bits, blue_bits, tuple(h_list))
    
    def get_hash(self):
        """
        Get transposition table key for this state (unused currently).
        Can be used for fast state lookups without zobrist hashing.
        """
        return (self.red_bits, self.blue_bits, self.heights)

    def generate_legal_states(self, is_red_turn, current_hash=None, zobrist_table=None, zobrist_red_turn=None):
        """
        Generate all legal moves from current position as (Action, NewState, NewHash) tuples.
        Supports both incremental zobrist hashing and non-hashing (for evaluation only).
        
        The generator yields three types of moves:
        1. MOVE: Moving stack to empty square or merging with own stack
        2. EAT: Capturing enemy stack if our height >= theirs
        3. CASCADE: Spreading tokens if stack height >= 2
        
        Args:
            is_red_turn: Boolean indicating whose turn (Red or Blue)
            current_hash: Current zobrist hash (for incremental updates)
            zobrist_table: Zobrist random table for hashing
            zobrist_red_turn: Zobrist value for turn indicator
            
        Yields:
            (Action, BitboardState, zobrist_hash) tuples for each legal move
        """
        my_bits = self.red_bits if is_red_turn else self.blue_bits
        opp_bits = self.blue_bits if is_red_turn else self.red_bits

        # Check if we should perform incremental zobrist hashing
        do_hashing = (current_hash is not None and 
                    zobrist_table is not None and 
                    zobrist_red_turn is not None)
        
        if do_hashing:
            # Start hash update
            base_hash = current_hash

            if is_red_turn:
                base_hash ^= zobrist_red_turn

            my_color = PlayerColor.RED if is_red_turn else PlayerColor.BLUE
            opp_color = my_color.opponent

        # Iterate through all pieces using bit manipulation
        # (temp_bits & -temp_bits) isolates the rightmost set bit efficiently
        temp_bits = my_bits
        while temp_bits:
            # Extract rightmost bit and convert to index
            idx = (temp_bits & -temp_bits).bit_length() - 1
            r, c = divmod(idx, 8)  # Convert 1D index to 2D coordinates
            curr_coord = Coord(r, c)
            h_from = self.heights[idx]

            # Try all four cardinal directions
            for direction in CARDINAL_DIRECTIONS:
                nr, nc = r + direction.r, c + direction.c
                if 0 <= nr < 8 and 0 <= nc < 8:
                    n_idx = nr * 8 + nc
                    target_mask = (1 << n_idx)
                
                    # Check if move is legal: empty square OR (enemy piece AND we can eat it)
                    if not (opp_bits & target_mask) or h_from >= self.heights[n_idx]:
                        new_state = self._apply_move(idx, n_idx, is_red_turn)
                    
                        new_h = None
                        if do_hashing:
                            new_h = base_hash
                            # Remove piece from source square
                            new_h ^= zobrist_table.get((idx, my_color, min(h_from, 12)), 0)
                            # If eating: remove opponent piece
                            if opp_bits & target_mask:
                                opp_h = self.heights[n_idx]
                                new_h ^= zobrist_table.get((n_idx, opp_color, min(opp_h, 12)), 0)
                            # If merging: remove old piece before adding combined stack
                            elif my_bits & target_mask:
                                old_h = self.heights[n_idx]
                                new_h ^= zobrist_table.get((n_idx, my_color, min(old_h, 12)), 0)
                            # Add piece to destination (now has combined height)
                            # Cap height at 12 for zobrist lookup to stay within table bounds
                            combined_height = new_state.heights[n_idx]
                            new_h ^= zobrist_table.get((n_idx, my_color, min(combined_height, 12)), 0)
                            # Add side-to-move marker only if the next side is Red
                            if not is_red_turn:
                                new_h ^= zobrist_red_turn
                    
                        # Determine action type based on whether we're capturing
                        action = MoveAction(curr_coord, direction) if not (opp_bits & target_mask) else EatAction(curr_coord, direction)
                        yield (action, new_state, new_h)

            # CASCADE MOVES (distribute stack across multiple squares)
            # Only possible if stack height >= 2
            if h_from >= 2:
                for direction in CARDINAL_DIRECTIONS:
                    new_state = self._apply_cascade(idx, direction, is_red_turn)
                    # Cascades involve:
                    # - Removing original stack
                    # - Pushing intermediate stacks away
                    # - Placing new tokens on multiple squares
                    # This is too complex for incremental XOR hashing.
                    # Return None to signal the Agent to recalculate hash from scratch.
                    yield (CascadeAction(curr_coord, direction), new_state, None)

            temp_bits &= (temp_bits - 1)

    def _apply_move(self, src_idx, dst_idx, is_red_turn):
        """
        Apply a move or eat action to create a new BitboardState.
        Handles: regular move, merge (move to own piece), and eat (capture enemy).
        
        Height logic: destination height = source height + old destination height
        - Move to empty: new height = source height
        - Merge with own: new height = source + own (stack grows)
        - Eat enemy: height remains the same 
        
        Args:
            src_idx: Source square index (1D: 0-63)
            dst_idx: Destination square index
            is_red_turn: Whose turn it is
            
        Returns:
            New BitboardState with move applied
        """
        new_h = list(self.heights)
        src_mask = (1 << src_idx)
        dst_mask = (1 << dst_idx)
        
        # Update heights: source becomes empty, destination grows
        moving_height = new_h[src_idx]

        my_bits = self.red_bits if is_red_turn else self.blue_bits
        opp_bits = self.blue_bits if is_red_turn else self.red_bits

        moving_to_own = bool(my_bits & dst_mask)
        eating_enemy = bool(opp_bits & dst_mask)

        new_h[src_idx] = 0

        if eating_enemy:
            # EAT: attacker height stays the same
            new_h[dst_idx] = moving_height
        elif moving_to_own:
            # MOVE merge: combine friendly stacks
            new_h[dst_idx] = moving_height + new_h[dst_idx]
        else:
            # MOVE to empty
            new_h[dst_idx] = moving_height

        if is_red_turn:
            # Red moves: set destination bit, clear source bit
            new_red = (self.red_bits & ~src_mask) | dst_mask
            # If eating blue piece, clear destination from blue_bits
            new_blue = self.blue_bits & ~dst_mask
            return BitboardState(new_red, new_blue, tuple(new_h))
        else:
            # Blue moves: set destination bit, clear source bit
            new_blue = (self.blue_bits & ~src_mask) | dst_mask
            # If eating red piece, clear destination from red_bits
            new_red = self.red_bits & ~dst_mask
            return BitboardState(new_red, new_blue, tuple(new_h))
    
    def _apply_cascade(self, src_idx, direction, is_red_turn):
        """
        Apply a cascade move: split stack and distribute tokens across squares.
        
        Cascade mechanics:
        1. Remove original stack from source square
        2. For each token in stack (1 to height):
           - If landing square has stack, push it in cascade direction
           - Place new token (height 1) on landing square
        3. Result: original stack distributed, intermediate stacks pushed away
        
        Args:
            src_idx: Source stack square index
            direction: Direction to cascade (N, S, E, W)
            is_red_turn: Whose turn it is
            
        Returns:
            New BitboardState after cascade completed
        """
        h_list = list(self.heights)
        r_bits = self.red_bits
        b_bits = self.blue_bits
        
        height = h_list[src_idx]
        dr, dc = direction.r, direction.c
        r, c = divmod(src_idx, BOARD_N)
        
        # Remove cascading stack from source
        h_list[src_idx] = 0
        if is_red_turn:
            r_bits &= ~(1 << src_idx)  # Clear red bit at source
        else:
            b_bits &= ~(1 << src_idx)  # Clear blue bit at source

        # Distribute tokens along cascade direction
        for i in range(1, height + 1):
            tr, tc = r + (dr * i), c + (dc * i)
            # Stop if cascade goes off board
            if 0 <= tr < BOARD_N and 0 <= tc < BOARD_N:
                t_idx = tr * BOARD_N + tc
                
                # If landing square has a stack, push it recursively
                if h_list[t_idx] > 0:
                    r_bits, b_bits, h_list = self._bit_push(t_idx, direction, r_bits, b_bits, h_list)
                
                # Place single token on this square
                h_list[t_idx] = 1
                if is_red_turn:
                    r_bits |= (1 << t_idx)  # Set red bit
                else:
                    b_bits |= (1 << t_idx)  # Set blue bit
                    
        return BitboardState(r_bits, b_bits, tuple(h_list))
    
    def is_terminal(self, is_red_turn: bool) -> bool:
        """
        Check if game is over (terminal state).
        
        Terminal conditions:
        1. PlayerColor.RED: All blue pieces eaten (red wins)
        2. PlayerColor.BLUE: All red pieces eaten (blue wins)
        3. True: Current player has no legal moves (draw/stalemate)
        4. False: Game continues
        
        Args:
            is_red_turn: Whose turn it is (not whose perspective to check)
            
        Returns:
            False = game continues
            True = current player trapped (no moves available)
            PlayerColor.RED/BLUE = someone is wiped out (winner)
        """
        # Check if either side is wiped out
        if self.red_bits == 0:
            return PlayerColor.BLUE  # All red pieces captured -> blue wins
        if self.blue_bits == 0:
            return PlayerColor.RED   # All blue pieces captured -> red wins
        
        # Check if current player has any legal moves
        for _ in self.generate_legal_states(is_red_turn):
            return False  # Found at least one legal move -> not terminal
            
        return True  # No moves found -> current player is trapped (draw/stalemate)
    
    def _bit_push(self, idx, direction, r_bits, b_bits, h_list):
        """
        Push a stack away in cascade direction (helper for _apply_cascade).
        Called when a cascading token lands on an occupied square.
        
        This recursively pushes stacks: if destination has stack, push that too.
        
        Args:
            idx: Source square index to push from
            direction: Push direction
            r_bits, b_bits: Current bitboards
            h_list: Current heights
            
        Returns:
            (new_r_bits, new_b_bits, new_h_list) after push
        """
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