"""
Usage Examples: Genetic Algorithm Weight Optimization

This file demonstrates how to use the GA optimization system in different ways.
"""

# ============================================================================
# EXAMPLE 1: Using Default Optimized Weights
# ============================================================================

# The agent automatically uses OPTIMAL_WEIGHTS from agent_weights.py:

from negamax_agent.program import Agent
from referee_modified.game import PlayerColor

# Create agent - it automatically loads optimized weights
agent = Agent(PlayerColor.RED)
print(f"Agent loaded with weights: {agent._evaluation_weights}")

# The agent now uses these weights in all evaluations during game play.
# No changes needed - just play games normally!


# ============================================================================
# EXAMPLE 2: Testing Custom Weights
# ============================================================================

from game_runner import play_game, run_benchmark

# Define custom weights to test
test_weights = {
    'mobility_weight': 0.7,      # Value moves more
    'material_weight': 12.0,     # Value material more
    'position_weight': 1.5,      # Value position less
    'threat_weight': 5.0,        # Penalize threats more
}

# Play 5 games with these weights
print("\nTesting custom weights...")
result = play_game(test_weights, num_games=5)
print(f"Result: {result}")

# Or run a full benchmark
print("\nBenchmarking custom weights...")
stats = run_benchmark(test_weights, num_games=10)
print(f"Win rate: {stats['win_rate']:.1%}")


# ============================================================================
# EXAMPLE 3: Running Quick Optimization (Testing)
# ============================================================================

from ga_optimizer import run_genetic_algorithm

# Quick test: 5 generations with small population
best = run_genetic_algorithm(
    generations=5,              # Just 5 generations for testing
    pop_size=10,                # Small population
    games_per_individual=3      # Few games (noisy but fast)
)

print(f"\n✓ Quick test complete")
print(f"  Best weights found: {best.weights}")


# ============================================================================
# EXAMPLE 4: Running Full Optimization
# ============================================================================

# Full optimization: 50 generations with larger population
# WARNING: This takes ~20 minutes on a typical machine

best = run_genetic_algorithm(
    generations=50,             # Full GA
    pop_size=20,                # Reasonable population
    games_per_individual=5      # Reasonable game count
)

print(f"\n✓ Optimization complete!")
print(f"  Best weights:")
for key, value in best.weights.items():
    print(f"    {key}: {value:.6f}")

# These weights are automatically exported to agent_weights.py
# and will be used by default in future runs!


# ============================================================================
# EXAMPLE 5: Manual Weight Injection (For Testing During GA)
# ============================================================================

# This is how the game runner injects weights during GA:

agent1 = Agent(PlayerColor.RED)
agent2 = Agent(PlayerColor.BLUE)

# Inject custom weights for testing
custom_weights = {
    'mobility_weight': 0.6,
    'material_weight': 11.0,
    'position_weight': 2.2,
    'threat_weight': 3.8,
}

agent1._evaluation_weights = custom_weights
print(f"\nAgent 1 weights overridden: {agent1._evaluation_weights}")

# Now agent1 uses custom_weights while agent2 uses OPTIMAL_WEIGHTS


# ============================================================================
# EXAMPLE 6: Comparing Before and After Optimization
# ============================================================================

print("\n" + "="*60)
print("WEIGHT OPTIMIZATION COMPARISON")
print("="*60)

# Original default weights
default_weights = {
    'mobility_weight': 0.5,
    'material_weight': 10.0,
    'position_weight': 2.0,
    'threat_weight': 4.0,
}

print(f"\n1. Default weights (before optimization):")
print(f"   {default_weights}")

# Benchmark default weights
print(f"\n   Benchmarking with 10 games...")
default_stats = run_benchmark(default_weights, num_games=10)
print(f"   Win rate: {default_stats['win_rate']:.1%}")

# After optimization (from agent_weights.py)
from agent_weights import OPTIMAL_WEIGHTS

print(f"\n2. Optimized weights (after GA):")
print(f"   {OPTIMAL_WEIGHTS}")

# Benchmark optimized weights
print(f"\n   Benchmarking with 10 games...")
optimized_stats = run_benchmark(OPTIMAL_WEIGHTS, num_games=10)
print(f"   Win rate: {optimized_stats['win_rate']:.1%}")

# Show improvement
improvement = (optimized_stats['win_rate'] - default_stats['win_rate']) * 100
print(f"\n3. Improvement: {improvement:+.1f} percentage points")


# ============================================================================
# EXAMPLE 7: Advanced - Custom GA Parameters
# ============================================================================

from ga_optimizer import initialize_population, evaluate_fitness, select_top_performers

# Manual GA loop for maximum control

print("\nRunning custom GA loop...")

# 1. Initialize population
population = initialize_population(pop_size=15)
print(f"Created population of {len(population)} individuals")

# 2. Evaluate first generation
print("Evaluating generation 1...")
for i, individual in enumerate(population):
    fitness = evaluate_fitness(individual, num_games=3)
    print(f"  Individual {i}: fitness = {fitness:.3f}")

# 3. Select survivors
survivors = select_top_performers(population, keep_ratio=0.5)
print(f"Selected {len(survivors)} survivors")

# 4. Continue with rest of GA...
# (see ga_optimizer.py for full implementation)


# ============================================================================
# EXAMPLE 8: Hyperparameter Tuning
# ============================================================================

print("\n" + "="*60)
print("TUNING MUTATION RATE")
print("="*60)

from ga_optimizer import create_next_generation

# Test different mutation rates
for mutation_rate in [0.05, 0.10, 0.15, 0.20, 0.25]:
    print(f"\nMutation rate: {mutation_rate:.0%}")
    
    # Create next generation with this mutation rate
    survivors = initialize_population(5)  # Dummy survivors
    for ind in survivors:
        ind.fitness = 0.5 + ind.weights['mobility_weight'] / 2  # Dummy fitness
    
    new_gen = create_next_generation(survivors, pop_size=10, mutation_rate=mutation_rate)
    
    # Show variance in generated weights
    mobility_values = [ind.weights['mobility_weight'] for ind in new_gen]
    import statistics
    print(f"  Material weight std dev: {statistics.stdev(mobility_values):.3f}")


# ============================================================================
# EXAMPLE 9: Export and Import Weights
# ============================================================================

print("\n" + "="*60)
print("MANUAL EXPORT/IMPORT")
print("="*60)

from ga_optimizer import Individual, export_weights
import importlib

# Create a best individual
best_individual = Individual({
    'mobility_weight': 0.75,
    'material_weight': 11.5,
    'position_weight': 2.3,
    'threat_weight': 4.2,
})
best_individual.fitness = 0.85

# Export to file
print("\nExporting to agent_weights.py...")
export_weights(best_individual, filename="agent_weights.py")

# Re-import to verify
print("Re-importing weights...")
import agent_weights
importlib.reload(agent_weights)
print(f"Imported weights: {agent_weights.OPTIMAL_WEIGHTS}")


# ============================================================================
# QUICK REFERENCE
# ============================================================================

"""
QUICK REFERENCE - Common Commands

1. Run full optimization (default):
   python ga_optimizer.py

2. Run quick test (5 generations):
   python quick_start.py --quick

3. Benchmark current weights:
   python quick_start.py --bench 10

4. Test agent with new weights:
   from game_runner import run_benchmark
   stats = run_benchmark(your_weights, num_games=5)

5. View current best weights:
   from agent_weights import OPTIMAL_WEIGHTS
   print(OPTIMAL_WEIGHTS)

6. Use optimized agent in game:
   from negamax_agent.program import Agent
   agent = Agent(PlayerColor.RED)  # Automatically loads best weights
"""

if __name__ == "__main__":
    print("\n✓ Examples file loaded - see code for usage patterns")
