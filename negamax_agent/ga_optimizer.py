# Genetic Algorithm Optimizer for Evaluation Weights
# Optimizes 4 weights: mobility, material, position, threat

import random
import copy
from typing import List, Tuple
from game_runner import play_game, play_single_game, evaluate_candidate


class Individual:
    """Represents a candidate solution with 4 evaluation weights and fitness score."""
    
    def __init__(self, weights=None):
        """
        Initialize an individual with weights.
        
        Args:
            weights: Dict with keys: 'mobility_weight', 'material_weight', 'position_weight', 'threat_weight'
                    If None, creates random weights
        """
        if weights is None:
            self.weights = {
                'mobility_weight': random.uniform(0.1, 2.0),
                'material_weight': random.uniform(5.0, 20.0),
                'position_weight': random.uniform(0.5, 5.0),
                'threat_weight': random.uniform(1.0, 8.0)
            }
        else:
            self.weights = copy.deepcopy(weights)
        
        self.fitness = None  # Will be set after evaluation
    
    def __repr__(self):
        return (f"Individual(mobility={self.weights['mobility_weight']:.3f}, "
                f"material={self.weights['material_weight']:.3f}, "
                f"position={self.weights['position_weight']:.3f}, "
                f"threat={self.weights['threat_weight']:.3f}, "
                f"fitness={self.fitness})")


def initialize_population(pop_size: int) -> List[Individual]:
    """
    Create initial population of random weight candidates.
    
    Args:
        pop_size: Number of individuals to create
        
    Returns:
        List of Individual objects with random weights
    """
    return [Individual() for _ in range(pop_size)]


def evaluate_fitness(individual: Individual, 
                     current_best: Individual,
                     num_matches: int = 5
) -> float:
    """
    Evaluate an individual against the current best individual 

    Each match consists of 2 games:
        1. candidate as RED, current_best as BLUE
        2. candidate as BLUE, current_best as RED 
    
    evaluate_candidate() returns a score out of 2.
    This function returns normalized fitness between 0.0 and 1.0.

    1.0 = candidate beat current best every game
    0.5 = candidate is roughly equal to current best
    0.0 = candidate lost every game
    """
    total_score = 0.0
    
    for _ in range(num_matches):
        # Play as RED with optimized weights vs BLUE random agent
        score = evaluate_candidate(
            candidate_weights=individual.weights,
            baseline_weights=current_best.weights
        )
        total_score += score
        
    # Max score is 2 per match
    fitness = total_score / (num_matches * 2)

    individual.fitness = fitness
    return fitness

def evaluate_population(
    population: List[Individual],
    current_best: Individual,
    num_matches: int = 3
) -> Individual:
    """
    Evaluate every individual against the current best.
    Return the strongest individual from this generation.
    """

    best_this_generation = None

    for individual in population:
        evaluate_fitness(
            individual=individual,
            current_best=current_best,
            num_matches=num_matches
        )

        if best_this_generation is None or individual.fitness > best_this_generation.fitness:
            best_this_generation = individual

    return best_this_generation

def select_top_performers(population: List[Individual], keep_ratio: float = 0.5) -> List[Individual]:
    """
    Select top performers (50% survival rate).
    
    Args:
        population: List of evaluated individuals
        keep_ratio: Fraction to keep (default 0.5 = top 50%)
        
    Returns:
        List of best-performing individuals
    """
    # Sort by fitness (descending)
    sorted_pop = sorted(population, key=lambda x: x.fitness, reverse=True)
    
    # Keep top half
    keep_count = max(1, int(len(population) * keep_ratio))
    return sorted_pop[:keep_count]


def crossover(parent1: Individual, parent2: Individual) -> Individual:
    """
    Create offspring by blending two parent weights.
    Uses weighted average: 0.6 * parent1 + 0.4 * parent2
    
    Args:
        parent1: First parent individual
        parent2: Second parent individual
        
    Returns:
        New Individual with blended weights
    """
    child_weights = {}
    
    for key in parent1.weights:
        # Weighted blend: 60% parent1, 40% parent2
        child_weights[key] = 0.6 * parent1.weights[key] + 0.4 * parent2.weights[key]
    
    return Individual(child_weights)


def mutate(individual: Individual, mutation_rate: float = 0.15) -> Individual:
    """
    Add random noise to weights (Gaussian mutation).
    
    Args:
        individual: Individual to mutate
        mutation_rate: Std dev of noise as % of current weight (default 15%)
        
    Returns:
        New mutated Individual
    """
    mutated = Individual(individual.weights)
    
    for key in mutated.weights:
        # Add Gaussian noise: std_dev = current_weight * mutation_rate
        noise = random.gauss(0, mutated.weights[key] * mutation_rate)
        mutated.weights[key] += noise
        
        # Clamp to reasonable ranges
        if key == 'mobility_weight':
            mutated.weights[key] = max(0.1, min(2.0, mutated.weights[key]))
        elif key == 'material_weight':
            mutated.weights[key] = max(5.0, min(20.0, mutated.weights[key]))
        elif key == 'position_weight':
            mutated.weights[key] = max(0.5, min(5.0, mutated.weights[key]))
        elif key == 'threat_weight':
            mutated.weights[key] = max(1.0, min(8.0, mutated.weights[key]))
    
    return mutated


def create_next_generation(survivors: List[Individual], 
                          pop_size: int,
                          mutation_rate: float = 0.15) -> List[Individual]:
    """
    Create new generation via crossover and mutation.
    
    Strategy:
    1. Keep best survivor (elitism)
    2. Fill remaining via:
       - 50% crossover between random survivors
       - 50% mutation of random survivors
    
    Args:
        survivors: List of survivors from previous generation
        pop_size: Target population size
        mutation_rate: Mutation noise level
        
    Returns:
        New generation (same size as original population)
    """
    new_generation = []
    
    # ELITISM: Keep best survivor unchanged
    best = max(survivors, key=lambda x: x.fitness)
    new_generation.append(Individual(best.weights))
    
    # Generate rest via crossover and mutation
    while len(new_generation) < pop_size:
        if random.random() < 0.5:
            # Crossover: blend two survivors
            p1 = random.choice(survivors)
            p2 = random.choice(survivors)
            offspring = crossover(p1, p2)
            new_generation.append(offspring)
        else:
            # Mutation: perturb a survivor
            parent = random.choice(survivors)
            offspring = mutate(parent, mutation_rate)
            new_generation.append(offspring)
    
    return new_generation


def export_weights(best_individual: Individual, filename: str = "agent_weights.py") -> None:
    """
    Export best weights to Python file for easy import.
    
    Creates agent_weights.py with OPTIMAL_WEIGHTS dict.
    
    Args:
        best_individual: Best individual from GA
        filename: Output filename
    """
    code = f"""# Auto-generated optimal weights from genetic algorithm
# DO NOT EDIT MANUALLY - use ga_optimizer.py to regenerate

OPTIMAL_WEIGHTS = {{
    'mobility_weight': {best_individual.weights['mobility_weight']:.6f},
    'material_weight': {best_individual.weights['material_weight']:.6f},
    'position_weight': {best_individual.weights['position_weight']:.6f},
    'threat_weight': {best_individual.weights['threat_weight']:.6f},
}}
"""
    
    with open(filename, 'w') as f:
        f.write(code)
    
    print(f"✓ Weights exported to {filename}")


def run_genetic_algorithm(generations: int = 50, 
                         pop_size: int = 20,
                         games_per_individual: int = 5) -> Individual:
    """
    Main genetic algorithm loop.
    
    Args:
        generations: Number of generations to run
        pop_size: Population size per generation
        games_per_individual: Games to play per evaluation
        
    Returns:
        Best Individual found
    """
    
    print(f"🧬 Starting Genetic Algorithm")
    print(f"   Generations: {generations}")
    print(f"   Population: {pop_size}")
    print(f"   Games per individual: {games_per_individual}")
    print()
    
    # Initialize population
    population = initialize_population(pop_size)
    best_individual = None
    best_fitness = -1
    
    for gen in range(generations):
        print(f"Generation {gen + 1}/{generations}")
        
        # Evaluate all individuals
        fitness_scores = []
        for i, individual in enumerate(population):
            fitness = evaluate_fitness(individual, games_per_individual)
            fitness_scores.append(fitness)
            print(f"  Individual {i + 1}/{pop_size}: fitness={fitness:.3f}")
        
        # Track best overall
        gen_best = max(population, key=lambda x: x.fitness)
        if gen_best.fitness > best_fitness:
            best_fitness = gen_best.fitness
            best_individual = copy.deepcopy(gen_best)
        
        avg_fitness = sum(fitness_scores) / len(fitness_scores)
        print(f"  Generation best: {gen_best.fitness:.3f}, average: {avg_fitness:.3f}")
        print(f"  Overall best so far: {best_fitness:.3f}")
        print()
        
        # Selection: keep top 50%
        survivors = select_top_performers(population, keep_ratio=0.5)
        
        # Create next generation
        population = create_next_generation(survivors, pop_size, mutation_rate=0.15)
    
    # Export best weights
    print(f"\n✓ Optimization complete!")
    print(f"  Best fitness: {best_fitness:.3f}")
    print(f"  Best weights:")
    for key, value in best_individual.weights.items():
        print(f"    {key}: {value:.6f}")
    
    export_weights(best_individual)
    return best_individual


if __name__ == "__main__":
    # Run optimization
    best = run_genetic_algorithm(generations=50, pop_size=20, games_per_individual=5)
