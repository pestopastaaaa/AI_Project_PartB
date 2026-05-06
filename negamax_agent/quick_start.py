#!/usr/bin/env python3
"""
Quick start script for genetic algorithm weight optimization.

Usage:
    python quick_start.py              # Run full GA
    python quick_start.py --test       # Test current weights (5 games)
    python quick_start.py --bench N    # Benchmark with N games
    python quick_start.py --quick      # Quick GA (5 gen, 6 pop, 4 games)
    python quick_start.py --debug      # Debug: baseline vs baseline
"""

import sys
import argparse
from ga_optimizer import run_genetic_algorithm
from game_runner import run_benchmark, run_fair_benchmark, play_single_game
from agent_weights import OPTIMAL_WEIGHTS

BASELINE_WEIGHTS = {
    'mobility_weight': 0.5,
    'material_weight': 10.0,
    'position_weight': 2.0,
    'threat_weight': 4.0,
}


def main():
    parser = argparse.ArgumentParser(description='GA Weight Optimization for Cascade')
    parser.add_argument('--test', action='store_true', 
                       help='Test current best weights (5 games)')
    parser.add_argument('--bench', type=int, metavar='N',
                       help='Benchmark current weights with N games')
    parser.add_argument('--quick', action='store_true',
                       help='Quick GA (5 generations, 6 population, 4 games)')
    parser.add_argument('--full', action='store_true',
                       help='Full GA (50 generations, 20 population, 5 games)')
    parser.add_argument('--debug', action='store_true',
                       help='Debug: test baseline vs baseline to check for bias')
    
    args = parser.parse_args()
    
    if args.debug:
        print("🐛 DEBUG: Testing baseline against itself...")
        print("   If RED wins >> 50%, placement/evaluation has RED bias\n")
        
        stats = run_fair_benchmark(
            weights=BASELINE_WEIGHTS,
            baseline_weights=BASELINE_WEIGHTS,
            num_games=20
        )
        
        if stats['red_wins'] > stats['blue_wins']:
            print(f"\n⚠️  RED BIAS DETECTED: {stats['red_wins']} > {stats['blue_wins']}")
            print("   Check placement strategy and PVS bounds!")
        else:
            print(f"\n✓ Balanced: RED {stats['red_wins']} ≈ BLUE {stats['blue_wins']}")
    
    elif args.test:
        print("🧪 Testing current best weights...\n")
        stats = run_fair_benchmark(
            weights=OPTIMAL_WEIGHTS,
            baseline_weights=BASELINE_WEIGHTS,
            num_games=5
        )
        
    elif args.bench:
        print(f"📊 Benchmarking current weights with {args.bench} games...\n")
        stats = run_fair_benchmark(
            weights=OPTIMAL_WEIGHTS,
            baseline_weights=BASELINE_WEIGHTS,
            num_games=args.bench
        )
        
    elif args.quick:
        print("⚡ Running QUICK GA (5 gen, 6 pop, 4 games)...\n")
        best = run_genetic_algorithm(
            generations=5,
            pop_size=6,
            games_per_individual=4
        )
        
    elif args.full:
        print("🚀 Running FULL GA (50 gen, 20 pop, 5 games)...\n")
        best = run_genetic_algorithm(
            generations=50,
            pop_size=20,
            games_per_individual=5
        )
        
    else:
        # Default: quick GA
        print("🚀 Running quick GA optimization...")
        print("   Use:")
        print("     --debug    to check for RED bias")
        print("     --test     to test current weights")
        print("     --bench N  to benchmark with N games")
        print("     --quick    for fast optimization (5 gen)")
        print("     --full     for full optimization (50 gen)")
        print()
        
        best = run_genetic_algorithm(
            generations=5,
            pop_size=6,
            games_per_individual=4
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)