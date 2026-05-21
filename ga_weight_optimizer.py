#!/usr/bin/env python3

import argparse
import asyncio
import csv
import importlib
import json
import random
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from referee.game import Player, PlayerColor, Action
from referee.run import run_game


# ============================================================
# CONFIG
# ============================================================

TARGET_AGENT_MODULE = "agent_pvs_aspiration_timed_drawaware_tuned"

RESULTS_DIR = Path("ga_results")
REPORT_TXT = RESULTS_DIR / "ga_weight_optimisation_report.txt"
CSV_PATH = RESULTS_DIR / "ga_weight_optimisation_candidates.csv"
BEST_JSON = RESULTS_DIR / "ga_best_weights.json"
BEST_SNIPPET = RESULTS_DIR / "ga_best_weights_snippet.py"


# Your current best stochastic hill-climbing tuned weights.
BASE_WEIGHTS = {
    "mobility_weight": 0.9161671791682355,
    "material_weight": 11.925241555130457,
    "position_weight": 1.9782186193202045,
    "threat_weight": 5.823321089650749,
    "stack_count_weight": 1.7409432907296907,
    "opp_elimination_weight": 19.36416955133935,
    "endgame_pursuit_weight": 5.738760598793771,
    "material_diff_weight": 2.210452892480853,
}


# Search close-ish to your current best.
WEIGHT_RANGES = {
    "mobility_weight": (0.65, 1.20),
    "material_weight": (9.5, 15.0),
    "position_weight": (1.0, 3.0),
    "threat_weight": (3.5, 8.5),
    "stack_count_weight": (0.7, 3.0),
    "opp_elimination_weight": (12.0, 26.0),
    "endgame_pursuit_weight": (3.5, 8.5),
    "material_diff_weight": (1.2, 3.4),
}


# Opponents that matter most for tuning.
BENCHMARK_OPPONENTS = [
    "greedy_eval_agent",
    "minimax_depth2_agent",
    "minimax_depth3_agent",
    "minimax_agent",
    "weighted_random_tactical_agent",
]


WIN_SCORE = 5.0
DRAW_SCORE = 0.0
LOSS_SCORE = -7.0
ERROR_SCORE = -25.0

DURATION_PENALTY_PER_SECOND = 0.0005
PLAYER_TIME_LIMIT_SECONDS = 180.0


# ============================================================
# HELPERS
# ============================================================

def log(message: str = ""):
    RESULTS_DIR.mkdir(exist_ok=True)
    with REPORT_TXT.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def load_agent_class(module_name: str):
    module = importlib.import_module(module_name)
    return module.Agent


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def random_weights():
    return {
        key: random.uniform(lo, hi)
        for key, (lo, hi) in WEIGHT_RANGES.items()
    }


def mutate_weights(weights, mutation_strength=0.12):
    child = dict(weights)

    for key, value in child.items():
        lo, hi = WEIGHT_RANGES[key]

        if random.random() < 0.75:
            factor = random.uniform(1.0 - mutation_strength, 1.0 + mutation_strength)
            child[key] = clamp(value * factor, lo, hi)

        # Occasional bigger exploration.
        if random.random() < 0.10:
            child[key] = random.uniform(lo, hi)

    return child


def crossover(parent_a, parent_b):
    child = {}

    for key in BASE_WEIGHTS.keys():
        lo, hi = WEIGHT_RANGES[key]

        r = random.random()

        if r < 0.40:
            value = parent_a[key]
        elif r < 0.80:
            value = parent_b[key]
        else:
            # Blended crossover.
            t = random.random()
            value = t * parent_a[key] + (1.0 - t) * parent_b[key]

        child[key] = clamp(value, lo, hi)

    return child


def save_best(weights):
    RESULTS_DIR.mkdir(exist_ok=True)

    BEST_JSON.write_text(json.dumps(weights, indent=2), encoding="utf-8")

    snippet = "OPTIMAL_WEIGHTS = " + json.dumps(weights, indent=4) + "\n"
    BEST_SNIPPET.write_text(snippet, encoding="utf-8")


# ============================================================
# PLAYER WRAPPER
# ============================================================

class GAPlayer(Player):
    """
    Wraps an agent and injects evaluation weights after construction.

    This means your Agent does not need to accept weights=... in __init__.
    """

    def __init__(
        self,
        color: PlayerColor,
        agent_cls,
        label: str,
        weights=None,
        random_placement=False,
        seed=0,
    ):
        super().__init__(color)
        self.agent = agent_cls(color)
        self.label = label

        if weights is not None and hasattr(self.agent, "_evaluation_weights"):
            self.agent._evaluation_weights = dict(weights)

        self.random_placement = random_placement
        self.rng = random.Random(seed)

        self.time_remaining = PLAYER_TIME_LIMIT_SECONDS
        self.total_nodes = 0
        self.turns_played = 0

    async def action(self) -> Action:
        start = time.time()

        try:
            # Random placement wrapper only for optional self-play diversity.
            if self.random_placement and getattr(self.agent.board, "phase").value == 0:
                if hasattr(self.agent, "_get_placement_moves"):
                    moves = self.agent._get_placement_moves()
                    if moves:
                        return self.rng.choice(moves)

            return self.agent.action(time_remaining=self.time_remaining)

        finally:
            elapsed = time.time() - start
            self.time_remaining -= elapsed

            self.total_nodes += getattr(self.agent, "nodes_explored", 0)
            self.turns_played += 1

            if self.time_remaining < -0.05:
                raise TimeoutError(
                    f"{self.label} exceeded simulated 180s clock "
                    f"by {-self.time_remaining:.3f}s"
                )

    async def update(self, color: PlayerColor, action: Action):
        self.agent.update(color, action)

    def __str__(self):
        return self.label


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class GameResult:
    candidate_id: int
    opponent: str
    candidate_colour: str
    result: str
    winner_label: str
    winner_colour: str
    duration_seconds: float
    time_remaining: float
    error: str


@dataclass
class Individual:
    id: int
    weights: dict
    fitness: float = 0.0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    errors: int = 0
    games: int = 0
    duration_seconds: float = 0.0


# ============================================================
# GAME RUNNERS
# ============================================================

async def play_candidate_vs_opponent(
    candidate_id,
    weights,
    opponent_module,
    candidate_as_red,
    seed,
):
    random.seed(seed)

    candidate_cls = load_agent_class(TARGET_AGENT_MODULE)
    opponent_cls = load_agent_class(opponent_module)

    candidate_label = f"candidate_{candidate_id}"
    opponent_label = opponent_module

    if candidate_as_red:
        red = GAPlayer(
            PlayerColor.RED,
            candidate_cls,
            candidate_label,
            weights=weights,
            random_placement=False,
            seed=seed + 1,
        )
        blue = GAPlayer(
            PlayerColor.BLUE,
            opponent_cls,
            opponent_label,
            weights=None,
            random_placement=False,
            seed=seed + 2,
        )
        candidate_colour = "RED"
        candidate_player = red
    else:
        red = GAPlayer(
            PlayerColor.RED,
            opponent_cls,
            opponent_label,
            weights=None,
            random_placement=False,
            seed=seed + 1,
        )
        blue = GAPlayer(
            PlayerColor.BLUE,
            candidate_cls,
            candidate_label,
            weights=weights,
            random_placement=False,
            seed=seed + 2,
        )
        candidate_colour = "BLUE"
        candidate_player = blue

    start = time.time()
    error = ""

    try:
        winner = await run_game(players=[red, blue], event_handlers=[])

        if winner is None:
            winner_label = "DRAW"
            winner_colour = "DRAW"
        else:
            winner_label = winner.label
            winner_colour = winner.color.name

    except Exception:
        winner_label = "ERROR"
        winner_colour = "ERROR"
        error = traceback.format_exc()

    duration = time.time() - start

    if winner_label == "DRAW":
        result = "DRAW"
    elif winner_label == "ERROR":
        result = "ERROR"
    elif winner_label == candidate_label:
        result = "WIN"
    else:
        result = "LOSS"

    return GameResult(
        candidate_id=candidate_id,
        opponent=opponent_module,
        candidate_colour=candidate_colour,
        result=result,
        winner_label=winner_label,
        winner_colour=winner_colour,
        duration_seconds=duration,
        time_remaining=candidate_player.time_remaining,
        error=error,
    )


async def play_candidate_vs_baseline_selfplay(
    candidate_id,
    candidate_weights,
    candidate_as_red,
    seed,
):
    """
    Candidate weights vs BASE_WEIGHTS using the same agent module.
    Random placement is enabled to diversify openings.
    """

    agent_cls = load_agent_class(TARGET_AGENT_MODULE)

    candidate_label = f"candidate_{candidate_id}"
    baseline_label = "baseline"

    if candidate_as_red:
        red = GAPlayer(
            PlayerColor.RED,
            agent_cls,
            candidate_label,
            weights=candidate_weights,
            random_placement=True,
            seed=seed + 1,
        )
        blue = GAPlayer(
            PlayerColor.BLUE,
            agent_cls,
            baseline_label,
            weights=BASE_WEIGHTS,
            random_placement=True,
            seed=seed + 2,
        )
        candidate_colour = "RED"
        candidate_player = red
    else:
        red = GAPlayer(
            PlayerColor.RED,
            agent_cls,
            baseline_label,
            weights=BASE_WEIGHTS,
            random_placement=True,
            seed=seed + 1,
        )
        blue = GAPlayer(
            PlayerColor.BLUE,
            agent_cls,
            candidate_label,
            weights=candidate_weights,
            random_placement=True,
            seed=seed + 2,
        )
        candidate_colour = "BLUE"
        candidate_player = blue

    start = time.time()
    error = ""

    try:
        winner = await run_game(players=[red, blue], event_handlers=[])

        if winner is None:
            winner_label = "DRAW"
            winner_colour = "DRAW"
        else:
            winner_label = winner.label
            winner_colour = winner.color.name

    except Exception:
        winner_label = "ERROR"
        winner_colour = "ERROR"
        error = traceback.format_exc()

    duration = time.time() - start

    if winner_label == "DRAW":
        result = "DRAW"
    elif winner_label == "ERROR":
        result = "ERROR"
    elif winner_label == candidate_label:
        result = "WIN"
    else:
        result = "LOSS"

    return GameResult(
        candidate_id=candidate_id,
        opponent="random_opening_baseline_selfplay",
        candidate_colour=candidate_colour,
        result=result,
        winner_label=winner_label,
        winner_colour=winner_colour,
        duration_seconds=duration,
        time_remaining=candidate_player.time_remaining,
        error=error,
    )


# ============================================================
# FITNESS
# ============================================================

def score_game(result: GameResult):
    if result.result == "WIN":
        score = WIN_SCORE
    elif result.result == "DRAW":
        score = DRAW_SCORE
    elif result.result == "LOSS":
        score = LOSS_SCORE
    else:
        score = ERROR_SCORE

    score -= result.duration_seconds * DURATION_PENALTY_PER_SECOND
    return score


async def evaluate_individual(individual, pairs_per_opponent, selfplay_pairs):
    start = time.time()
    results = []

    log()
    log("=" * 80)
    log(f"EVALUATING INDIVIDUAL {individual.id}")
    log(json.dumps(individual.weights, indent=2))
    log("=" * 80)

    for opponent_index, opponent in enumerate(BENCHMARK_OPPONENTS):
        for pair in range(1, pairs_per_opponent + 1):
            for candidate_as_red in (True, False):
                seed = (
                    10_000_000
                    + individual.id * 100_000
                    + opponent_index * 10_000
                    + pair * 10
                    + (0 if candidate_as_red else 1)
                )

                result = await play_candidate_vs_opponent(
                    individual.id,
                    individual.weights,
                    opponent,
                    candidate_as_red,
                    seed,
                )

                results.append(result)

                log(
                    f"vs {opponent:<28} "
                    f"{result.candidate_colour:<4} "
                    f"{result.result:<5} "
                    f"winner={result.winner_label:<18} "
                    f"dur={result.duration_seconds:.1f}s "
                    f"time_left={result.time_remaining:.1f}s"
                )

                if result.error:
                    log("ERROR:")
                    log(result.error)

    # Optional self-play. Keep this small so GA does not optimise for draws.
    for pair in range(1, selfplay_pairs + 1):
        for candidate_as_red in (True, False):
            seed = (
                20_000_000
                + individual.id * 100_000
                + pair * 10
                + (0 if candidate_as_red else 1)
            )

            result = await play_candidate_vs_baseline_selfplay(
                individual.id,
                individual.weights,
                candidate_as_red,
                seed,
            )

            results.append(result)

            log(
                f"selfplay-baseline {result.candidate_colour:<4} "
                f"{result.result:<5} "
                f"winner={result.winner_label:<18} "
                f"dur={result.duration_seconds:.1f}s "
                f"time_left={result.time_remaining:.1f}s"
            )

            if result.error:
                log("ERROR:")
                log(result.error)

    individual.fitness = sum(score_game(r) for r in results)
    individual.wins = sum(r.result == "WIN" for r in results)
    individual.losses = sum(r.result == "LOSS" for r in results)
    individual.draws = sum(r.result == "DRAW" for r in results)
    individual.errors = sum(r.result == "ERROR" for r in results)
    individual.games = len(results)
    individual.duration_seconds = time.time() - start

    log("-" * 80)
    log(
        f"Individual {individual.id} summary: "
        f"fitness={individual.fitness:.3f}, "
        f"W={individual.wins}, L={individual.losses}, "
        f"D={individual.draws}, E={individual.errors}, "
        f"duration={individual.duration_seconds:.1f}s"
    )
    log("-" * 80)

    return individual


# ============================================================
# GA
# ============================================================

def make_initial_population(pop_size):
    population = []

    population.append(Individual(id=0, weights=dict(BASE_WEIGHTS)))

    while len(population) < min(pop_size, 4):
        population.append(
            Individual(
                id=len(population),
                weights=mutate_weights(BASE_WEIGHTS, mutation_strength=0.10),
            )
        )

    while len(population) < pop_size:
        population.append(
            Individual(
                id=len(population),
                weights=random_weights(),
            )
        )

    return population


def tournament_select(population, k=3):
    candidates = random.sample(population, min(k, len(population)))
    candidates.sort(key=lambda ind: ind.fitness, reverse=True)
    return candidates[0]


def write_csv(all_individuals):
    RESULTS_DIR.mkdir(exist_ok=True)

    fieldnames = [
        "id",
        "fitness",
        "wins",
        "losses",
        "draws",
        "errors",
        "games",
        "duration_seconds",
        *BASE_WEIGHTS.keys(),
    ]

    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for ind in all_individuals:
            row = {
                "id": ind.id,
                "fitness": f"{ind.fitness:.4f}",
                "wins": ind.wins,
                "losses": ind.losses,
                "draws": ind.draws,
                "errors": ind.errors,
                "games": ind.games,
                "duration_seconds": f"{ind.duration_seconds:.3f}",
            }
            row.update({k: f"{v:.6f}" for k, v in ind.weights.items()})
            writer.writerow(row)


async def run_ga(
    generations,
    pop_size,
    pairs_per_opponent,
    selfplay_pairs,
    elite_count,
    mutation_strength,
):
    RESULTS_DIR.mkdir(exist_ok=True)
    REPORT_TXT.write_text("GENETIC ALGORITHM WEIGHT OPTIMISATION REPORT\n", encoding="utf-8")

    log(f"Target agent module: {TARGET_AGENT_MODULE}")
    log(f"Benchmark opponents: {BENCHMARK_OPPONENTS}")
    log(f"Population size: {pop_size}")
    log(f"Generations: {generations}")
    log(f"Pairs per opponent: {pairs_per_opponent}")
    log(f"Selfplay pairs: {selfplay_pairs}")
    log(f"Elite count: {elite_count}")
    log(f"Mutation strength: {mutation_strength}")
    log("=" * 80)

    next_id = 0
    population = []

    for ind in make_initial_population(pop_size):
        ind.id = next_id
        next_id += 1
        population.append(ind)

    all_evaluated = []
    global_best = None

    for generation in range(1, generations + 1):
        log()
        log("#" * 80)
        log(f"GENERATION {generation}/{generations}")
        log("#" * 80)

        evaluated = []

        for ind in population:
            evaluated_ind = await evaluate_individual(
                ind,
                pairs_per_opponent=pairs_per_opponent,
                selfplay_pairs=selfplay_pairs,
            )

            evaluated.append(evaluated_ind)
            all_evaluated.append(evaluated_ind)

            if (
                global_best is None
                or (
                    evaluated_ind.fitness > global_best.fitness
                    and evaluated_ind.losses == 0
                    and evaluated_ind.errors == 0
                )
            ):
                global_best = evaluated_ind
                save_best(global_best.weights)

        evaluated.sort(key=lambda ind: ind.fitness, reverse=True)
        best = evaluated[0]

        log()
        log(f"GENERATION {generation} BEST:")
        log(
            f"id={best.id}, fitness={best.fitness:.3f}, "
            f"W={best.wins}, L={best.losses}, D={best.draws}, E={best.errors}"
        )
        log(json.dumps(best.weights, indent=2))

        if global_best is not None:
            log()
            log("GLOBAL BEST SO FAR:")
            log(
                f"id={global_best.id}, fitness={global_best.fitness:.3f}, "
                f"W={global_best.wins}, L={global_best.losses}, "
                f"D={global_best.draws}, E={global_best.errors}"
            )
            log(json.dumps(global_best.weights, indent=2))

        write_csv(all_evaluated)

        # Build next generation.
        next_population = []

        # Elitism.
        for elite in evaluated[:elite_count]:
            next_population.append(
                Individual(id=next_id, weights=dict(elite.weights))
            )
            next_id += 1

        # Crossover + mutation.
        while len(next_population) < pop_size:
            parent_a = tournament_select(evaluated)
            parent_b = tournament_select(evaluated)

            child_weights = crossover(parent_a.weights, parent_b.weights)
            child_weights = mutate_weights(child_weights, mutation_strength)

            next_population.append(
                Individual(id=next_id, weights=child_weights)
            )
            next_id += 1

        population = next_population

    log()
    log("#" * 80)
    log("FINAL GA BEST")
    log("#" * 80)

    if global_best is None:
        log("No valid individual evaluated.")
        return None

    save_best(global_best.weights)

    log(
        f"id={global_best.id}, fitness={global_best.fitness:.3f}, "
        f"W={global_best.wins}, L={global_best.losses}, "
        f"D={global_best.draws}, E={global_best.errors}"
    )
    log(json.dumps(global_best.weights, indent=2))

    print("\nBest GA weights:")
    print(json.dumps(global_best.weights, indent=2))
    print(f"\nSaved to: {BEST_SNIPPET}")

    return global_best


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--overnight", action="store_true")

    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--pop-size", type=int, default=None)
    parser.add_argument("--pairs", type=int, default=None)
    parser.add_argument("--selfplay-pairs", type=int, default=None)

    return parser.parse_args()


async def main():
    args = parse_args()

    if args.quick:
        generations = 2
        pop_size = 4
        pairs = 1
        selfplay_pairs = 0
        elite_count = 1
        mutation_strength = 0.12

    elif args.full:
        generations = 6
        pop_size = 8
        pairs = 1
        selfplay_pairs = 1
        elite_count = 2
        mutation_strength = 0.12

    elif args.overnight:
        generations = 12
        pop_size = 10
        pairs = 1
        selfplay_pairs = 1
        elite_count = 2
        mutation_strength = 0.10

    else:
        generations = 4
        pop_size = 6
        pairs = 1
        selfplay_pairs = 0
        elite_count = 1
        mutation_strength = 0.12

    if args.generations is not None:
        generations = args.generations

    if args.pop_size is not None:
        pop_size = args.pop_size

    if args.pairs is not None:
        pairs = args.pairs

    if args.selfplay_pairs is not None:
        selfplay_pairs = args.selfplay_pairs

    random.seed(12345)

    await run_ga(
        generations=generations,
        pop_size=pop_size,
        pairs_per_opponent=pairs,
        selfplay_pairs=selfplay_pairs,
        elite_count=elite_count,
        mutation_strength=mutation_strength,
    )


if __name__ == "__main__":
    asyncio.run(main())