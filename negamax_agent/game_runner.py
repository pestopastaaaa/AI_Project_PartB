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
from referee.game.constants import MAX_TURNS, PLACEMENT_TURNS

BASELINE_WEIGHTS = {
    'mobility_weight': 0.5,
    'material_weight': 10.0,
    'position_weight': 2.0,
    'threat_weight': 4.0,
}


def play_single_game(weights: dict, red_is_optimized: bool = True, max_turns: int = None) -> str:
    """
    Plays games between optimized negamax agent and baseline negamax agent
    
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
    red_agent = NegamaxAgent(PlayerColor.RED)
    blue_agent = NegamaxAgent(PlayerColor.BLUE)
    
    # Choose which side gets the GA candidate weights
    opt_agent = red_agent if red_is_optimized else blue_agent
    baseline_agent = blue_agent if red_is_optimized else red_agent

    # Inject weights
    opt_agent._evaluation_weights = weights
    baseline_agent._evaluation_weights = BASELINE_WEIGHTS

    if max_turns is None:
        max_turns = PLACEMENT_TURNS + MAX_TURNS
        
    # Game loop
    turn = 0
    while turn < max_turns:
        # Get current player
        if board.turn_color == PlayerColor.RED:
            current_agent = red_agent
        else:
            current_agent = blue_agent

        # store who made the actin BEFORE applying it
        action_color = board.turn_color
            
        # Get action
        try:
            action = current_agent.action(time_remaining=10.0, space_remaining=100)
            if action is None:
                winner = PlayerColor.BLUE if action_color == PlayerColor.RED else PlayerColor.RED
                return "RED_WIN" if winner == PlayerColor.RED else "BLUE_WIN"
        except Exception as e:
            print(f"Error getting action: {e}")
            return "DRAW"


        # Apply action
        try:
            board.apply_action(action)
            red_agent.update(action_color, action, time_remaining=10.0, space_remaining=100)
            blue_agent.update(action_color, action, time_remaining=10.0, space_remaining=100)
        except Exception as e:
            print(f"Error applying action: {e}")
            return "DRAW"
        
        # Avoid declaring a winner before both players have had a chance to place.
        turn += 1

        if turn >= PLACEMENT_TURNS:
            if board.red_tokens == 0:
                return "BLUE_WIN"

            if board.blue_tokens == 0:
                return "RED_WIN"
        
    # Max turns reached - decide by remaining token count
    if board.red_tokens > board.blue_tokens:
        return "RED_WIN"

    if board.blue_tokens > board.red_tokens:
        return "BLUE_WIN"

    return "DRAW"

def play_random_vs_random(max_turns: int = None) -> str:
    """
    Debug test: play RandomAgent RED vs RandomAgent BLUE.
    """

    board = Board()

    red_agent = RandomAgent(PlayerColor.RED)
    blue_agent = RandomAgent(PlayerColor.BLUE)

    if max_turns is None:
        max_turns = PLACEMENT_TURNS + MAX_TURNS
    
    turn = 0

    while turn < max_turns:
        action_color = board.turn_color
        current_agent = red_agent if action_color == PlayerColor.RED else blue_agent

        try:
            action = current_agent.action(time_remaining=10.0, space_remaining=100)

            if action is None:
                winner = PlayerColor.BLUE if action_color == PlayerColor.RED else PlayerColor.RED

                return "RED_WIN" if winner == PlayerColor.RED else "BLUE_WIN"

        except Exception as e:
            return "DRAW"

        try:
            board.apply_action(action)

            red_agent.update(action_color, action, time_remaining=10.0, space_remaining=100)
            blue_agent.update(action_color, action, time_remaining=10.0, space_remaining=100)

        except Exception as e:
            return "DRAW"

        turn += 1

        if turn >= PLACEMENT_TURNS:
            if board.red_tokens == 0:
                return "BLUE_WIN"

            if board.blue_tokens == 0:
                return "RED_WIN"
    
    # Max turns reached - decide by remaining token count
    if board.red_tokens > board.blue_tokens:
        return "RED_WIN"

    if board.blue_tokens > board.red_tokens:
        return "BLUE_WIN"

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
    counts = {
        "RED_WIN": results.count("RED_WIN"),
        "BLUE_WIN": results.count("BLUE_WIN"),
        "DRAW": results.count("DRAW"),
    }
    return max(counts, key=counts.get)


def run_benchmark(weights: dict, num_games: int = 10) -> dict:
    """
    Run comprehensive benchmark of given weights.
    
    Optimized agent alternates between RED and BLUE
    Win rate is calculate from optimized agent perspective (wins / total games)
    """
    
    print(f"Benchmarking weights: {weights}")
    results = []

    optimized_wins = 0
    optimized_losses = 0
    draws = 0

    red_wins = 0
    blue_wins = 0  
    
    for i in range(num_games):
        red_is_optimized = (i % 2 == 0)  # Alternate perspectives

        result = play_single_game(weights, red_is_optimized=red_is_optimized)
        results.append(result)
    
        if result == "RED_WIN":
            red_wins += 1
        elif result == "BLUE_WIN":
            blue_wins += 1
        else:
            draws += 1
    
        optimized_won = (
            (red_is_optimized and result == "RED_WIN") or
            ((not red_is_optimized) and result == "BLUE_WIN")
        )

        optimized_lost = (
            (red_is_optimized and result == "BLUE_WIN") or
            ((not red_is_optimized) and result == "RED_WIN")
        )

        if optimized_won:
            optimized_wins += 1
            outcome = "OPT_WIN"
        elif optimized_lost:
            optimized_losses += 1
            outcome = "OPT_LOSS"
        else:
            outcome = "DRAW"

        side = "RED" if red_is_optimized else "BLUE"
        print(f"  Game {i + 1}/{num_games}: optimized={side}, result={result}, outcome={outcome}")
    
    return {
        'optimized_wins': optimized_wins,
        'optimized_losses': optimized_losses,
        'red_wins': red_wins,
        'blue_wins': blue_wins,
        'draws': draws,
        'win_rate': optimized_wins / num_games,
        'score_rate': (optimized_wins + 0.5 * draws) / num_games,
        'results': results
    }

def run_fair_benchmark(weights: dict, baseline_weights: dict, num_games: int = 20) -> dict:
    """
    Fair benchmark: test candidate weights vs baseline, both alternating sides.
    
    Args:
        weights: Candidate weight configuration
        baseline_weights: Baseline weight configuration (from BASELINE_WEIGHTS)
        num_games: Number of games (should be even for perfect balance)
        
    Returns:
        Dict with detailed statistics
    """
    
    if num_games % 2 != 0:
        print(f"⚠️  num_games={num_games} should be even. Using {num_games + 1}")
        num_games += 1
    
    candidate_wins = 0
    candidate_losses = 0
    draws = 0
    
    red_wins = 0
    blue_wins = 0
    
    total_red_tokens = 0
    total_blue_tokens = 0
    
    print(f"Benchmarking candidate vs baseline ({num_games} games):")
    
    for i in range(num_games):
        # Alternate: candidate plays RED on even turns, BLUE on odd turns
        candidate_is_red = (i % 2 == 0)
        
        result = play_single_game(weights, red_is_optimized=candidate_is_red)
        
        # Determine outcome from candidate's perspective
        if candidate_is_red:
            if result == "RED_WIN":
                candidate_wins += 1
            elif result == "BLUE_WIN":
                candidate_losses += 1
            else:
                draws += 1
        else:  # candidate is BLUE
            if result == "BLUE_WIN":
                candidate_wins += 1
            elif result == "RED_WIN":
                candidate_losses += 1
            else:
                draws += 1
        
        # Track RED wins separately
        if result == "RED_WIN":
            red_wins += 1
        elif result == "BLUE_WIN":
            blue_wins += 1
        
        side = "RED" if candidate_is_red else "BLUE"
        outcome = "WIN" if (
            (candidate_is_red and result == "RED_WIN") or 
            (not candidate_is_red and result == "BLUE_WIN")
        ) else ("LOSS" if result != "DRAW" else "DRAW")
        
        print(f"  Game {i + 1:2d}/{num_games}: candidate={side:4s}, result={result:9s}, outcome={outcome}")
    
    win_rate = candidate_wins / num_games
    score_rate = (candidate_wins + 0.5 * draws) / num_games
    
    print()
    print("=" * 60)
    print(f"CANDIDATE PERSPECTIVE:")
    print(f"  Wins:     {candidate_wins}/{num_games}")
    print(f"  Losses:   {candidate_losses}/{num_games}")
    print(f"  Draws:    {draws}/{num_games}")
    print(f"  Win rate: {win_rate:.1%}")
    print(f"  Score rate: {score_rate:.1%}")
    print()
    print(f"SIDE PERSPECTIVE:")
    print(f"  RED wins:  {red_wins}/{num_games} ({red_wins/num_games:.1%})")
    print(f"  BLUE wins: {blue_wins}/{num_games} ({blue_wins/num_games:.1%})")
    print(f"  Draws:     {draws}/{num_games}")
    print("=" * 60)
    
    return {
        'candidate_wins': candidate_wins,
        'candidate_losses': candidate_losses,
        'draws': draws,
        'win_rate': win_rate,
        'score_rate': score_rate,
        'red_wins': red_wins,
        'blue_wins': blue_wins,
    }


if __name__ == "__main__":
    red_wins = 0
    blue_wins = 0
    draws = 0

    for i in range(50):
        result = play_random_vs_random()
        print(f"Random vs random game {i + 1}/50: {result}")

        if result == "RED_WIN":
            red_wins += 1
        elif result == "BLUE_WIN":
            blue_wins += 1
        else:
            draws += 1

    print()
    print(f"Red wins: {red_wins}")
    print(f"Blue wins: {blue_wins}")
    print(f"Draws: {draws}")
