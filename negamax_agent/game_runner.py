# Game Runner for GA Optimization
# Plays games between optimized agent and random agent

import sys
import os
from multiprocessing import Pool
from typing import Literal
import referee_modified
import asyncio

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from referee_modified.game import PlayerColor
from referee_modified.game.board import Board
from negamax_agent.program import Agent as NegamaxAgent
from referee_modified.game.constants import MAX_TURNS, PLACEMENT_TURNS
from referee_modified.run import run_game
from ga_player import GAPlayer

async def play_single_game_async(candidate_weights, baseline_weights, candidate_color):
    red_weights = candidate_weights if candidate_color == PlayerColor.RED else baseline_weights
    blue_weights = candidate_weights if candidate_color == PlayerColor.BLUE else baseline_weights

    red_player = GAPlayer(PlayerColor.RED, red_weights)
    blue_player = GAPlayer(PlayerColor.BLUE, blue_weights)

    winner = await run_game(
        players=[red_player, blue_player],
        event_handlers=[]
    )

    if winner is None:
        return "DRAW"
    
    return winner.color

def play_single_game(candidate_weights, baseline_weights, candidate_color):
    return asyncio.run(
        play_single_game_async(candidate_weights, baseline_weights, candidate_color)
    )

def evaluate_candidate(candidate_weights, baseline_weights):
    score = 0

    result = play_single_game(
            candidate_weights,
            baseline_weights,
            PlayerColor.RED
    )

    if result == PlayerColor.RED:
        score += 1
    elif result == "DRAW":
        score += 0.5
    
    result = play_single_game(
            candidate_weights,
            baseline_weights,
            PlayerColor.BLUE
    )

    if result == PlayerColor.BLUE:
        score += 1
    elif result == "DRAW":
        score += 0.5
    
    return score 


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
        "DRAW": results.count("DRAW")
    }

    return max(counts, key=counts.get)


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
