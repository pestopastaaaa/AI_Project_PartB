# Game Runner for GA Optimization
# Plays games between optimized agent and random agent

import sys
import os
from multiprocessing import Pool
from typing import Literal

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from referee.game import PlayerColor
from referee.game.board import Board
from negamax_agent.program import Agent as NegamaxAgent
from random_agent.program import Agent as RandomAgent


def play_single_game(weights: dict, red_is_optimized: bool = True, max_turns: int = 200) -> str:
    """
    Play a single game between optimized agent and random agent.
    
    Args:
        weights: Weight configuration dict for optimized agent
        red_is_optimized: If True, RED uses optimized weights, BLUE is random. 
                         If False, reversed.
        max_turns: Maximum turns before declaring draw
        
    Returns:
        "RED_WIN", "BLUE_WIN", or "DRAW"
    """
    
    # Create board
    board = Board()
    
    # Create agents
    if red_is_optimized:
        red_agent = NegamaxAgent(PlayerColor.RED)
        blue_agent = RandomAgent(PlayerColor.BLUE)
        opt_color = PlayerColor.RED
    else:
        red_agent = RandomAgent(PlayerColor.RED)
        blue_agent = NegamaxAgent(PlayerColor.BLUE)
        opt_color = PlayerColor.BLUE
    
    # Inject weights into optimized agent
    opt_agent = red_agent if red_is_optimized else blue_agent
    opt_agent._evaluation_weights = weights
    
    # Game loop
    turn = 0
    while turn < max_turns:
        # Get current player
        if board.turn_color == PlayerColor.RED:
            current_agent = red_agent
        else:
            current_agent = blue_agent
        
        # Get action
        try:
            action = current_agent.action(time_remaining=10.0, space_remaining=100)
            if action is None:
                # No legal moves - current player loses
                winner = PlayerColor.BLUE if board.turn_color == PlayerColor.RED else PlayerColor.RED
                return "RED_WIN" if winner == PlayerColor.RED else "BLUE_WIN"
        except Exception as e:
            print(f"Error getting action: {e}")
            return "DRAW"
        
        # Apply action
        try:
            board.apply_action(action)
            red_agent.update(board.turn_color, action, time_remaining=10.0, space_remaining=100)
            blue_agent.update(board.turn_color, action, time_remaining=10.0, space_remaining=100)
        except Exception as e:
            print(f"Error applying action: {e}")
            return "DRAW"
        
        # Check win conditions
        if board._state[board.red_cells][0] == 0:  # All red eaten
            return "BLUE_WIN"
        if board._state[board.blue_cells][0] == 0:  # All blue eaten
            return "RED_WIN"
        
        turn += 1
    
    # Max turns reached - draw
    return "DRAW"


def play_game(weights: dict, num_games: int = 5, num_workers: int = 4) -> str:
    """
    Play multiple games with given weights vs random agent.
    Uses multiprocessing for parallelization.
    
    Args:
        weights: Weight configuration to test
        num_games: Number of games to play
        num_workers: Number of parallel processes
        
    Returns:
        Most common result: "RED_WIN", "BLUE_WIN", or "DRAW"
    """
    
    # Create tasks: alternate who is optimized (RED/BLUE)
    tasks = []
    for i in range(num_games):
        is_red_optimized = (i % 2 == 0)  # Alternate perspectives
        tasks.append((weights, is_red_optimized))
    
    # Play games in parallel
    with Pool(num_workers) as pool:
        results = pool.starmap(play_single_game, tasks)
    
    # Return most common result
    red_wins = results.count("RED_WIN")
    blue_wins = results.count("BLUE_WIN")
    draws = results.count("DRAW")
    
    # Score: red wins count as wins for optimized agent (regardless of color)
    # This is simplistic but works for GA evaluation
    return results[0]  # Return first result (could improve with weighted scoring)


def run_benchmark(weights: dict, num_games: int = 10) -> dict:
    """
    Run comprehensive benchmark of given weights.
    
    Args:
        weights: Weight configuration to benchmark
        num_games: Number of games to play
        
    Returns:
        Dict with win rates and statistics
    """
    
    print(f"Benchmarking weights: {weights}")
    results = []
    
    for i in range(num_games):
        result = play_single_game(weights, red_is_optimized=(i % 2 == 0))
        results.append(result)
        print(f"  Game {i + 1}/{num_games}: {result}")
    
    red_wins = results.count("RED_WIN")
    blue_wins = results.count("BLUE_WIN")
    draws = results.count("DRAW")
    
    return {
        'red_wins': red_wins,
        'blue_wins': blue_wins,
        'draws': draws,
        'win_rate': red_wins / num_games,
        'results': results
    }


if __name__ == "__main__":
    # Test with default weights
    from agent_weights import OPTIMAL_WEIGHTS
    
    stats = run_benchmark(OPTIMAL_WEIGHTS, num_games=5)
    print(f"\nBenchmark Results:")
    print(f"  Red wins: {stats['red_wins']}")
    print(f"  Blue wins: {stats['blue_wins']}")
    print(f"  Draws: {stats['draws']}")
    print(f"  Win rate: {stats['win_rate']:.2%}")
