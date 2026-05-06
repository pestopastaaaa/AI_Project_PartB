#!/usr/bin/env python3
"""
Quick start script for genetic algorithm weight optimization.

Usage:
    python quick_start.py              # Run full GA (50 generations)
    python quick_start.py --test       # Test current best weights
    python quick_start.py --bench 10   # Benchmark with 10 games
"""

import sys
import argparse
from ga_optimizer import run_genetic_algorithm
from game_runner import run_benchmark
from agent_weights import OPTIMAL_WEIGHTS


def main():
    parser = argparse.ArgumentParser(description='GA Weight Optimization')
    parser.add_argument('--test', action='store_true', 
                       help='Test current best weights (5 games)')
    parser.add_argument('--bench', type=int, metavar='N',
                       help='Benchmark current weights with N games')
    parser.add_argument('--quick', action='store_true',
                       help='Quick GA (10 generations, 10 population, 3 games)')
    parser.add_argument('--full', action='store_true',
                       help='Full GA (50 generations, 20 population, 5 games)')
    
    args = parser.parse_args()
    
    if args.test:
        # Test current weights
        print("🧪 Testing current best weights...")
        stats = run_benchmark(OPTIMAL_WEIGHTS, num_games=5)
        print(f"  Optimized wins: {stats['optimized_wins']}")
        print(f"  Optimized losses: {stats['optimized_losses']}")
        print(f"  Red wins: {stats['red_wins']}")
        print(f"  Blue wins: {stats['blue_wins']}")
        print(f"  Draws: {stats['draws']}")
        print(f"  Win rate: {stats['win_rate']:.1%}")
        print(f"  Score rate: {stats['score_rate']:.1%}")
        
    elif args.bench:
        # Benchmark with custom number of games
        print(f"📊 Benchmarking with {args.bench} games...")
        stats = run_benchmark(OPTIMAL_WEIGHTS, num_games=args.bench)
        print(f"  Optimized wins: {stats['optimized_wins']}")
        print(f"  Optimized losses: {stats['optimized_losses']}")
        print(f"\n✓ Benchmark Results:")
        print(f"  Red wins: {stats['red_wins']}")
        print(f"  Blue wins: {stats['blue_wins']}")
        print(f"  Draws: {stats['draws']}")
        print(f"  Win rate: {stats['win_rate']:.1%}")
        print(f"  Score rate: {stats['score_rate']:.1%}")
        
    elif args.quick:
        # Quick optimization
        print("⚡ Running QUICK optimization (5 gen, 6 pop, 4 games)...")
        best = run_genetic_algorithm(
            generations=5,
            pop_size=6,
            games_per_individual=4
        )
        
    elif args.full:
        # Full optimization
        print("🚀 Running FULL optimization (50 gen, 20 pop, 5 games)...")
        best = run_genetic_algorithm(
            generations=50,
            pop_size=20,
            games_per_individual=5
        )
        
    else:
        # Default: full optimization
        print("🚀 Running full optimization...")
        print("   (use --quick for faster test, --bench N to benchmark current weights)")
        print()
        best = run_genetic_algorithm(
            generations=50,
            pop_size=20,
            games_per_individual=5
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️  Optimization interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
