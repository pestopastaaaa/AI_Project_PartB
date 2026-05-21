import asyncio
import csv
import importlib
import json
import random
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from referee_modified.game import Player, PlayerColor, Action
from referee_modified.run import run_game


# ============================================================
# CONFIG
# ============================================================

TARGET_AGENT_MODULE = "agent_pvs_aspiration_timed_drawaware_tuned"

# Your current best weights.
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

# Keep ranges narrow-ish. You already have a strong agent.
WEIGHT_RANGES = {
    "mobility_weight": (0.75, 1.10),
    "material_weight": (10.8, 13.2),
    "position_weight": (1.5, 2.5),
    "threat_weight": (4.5, 7.2),
    "stack_count_weight": (1.0, 2.5),
    "opp_elimination_weight": (15.0, 24.0),
    "endgame_pursuit_weight": (4.5, 7.2),
    "material_diff_weight": (1.6, 2.9),
}

# Main differentiators. Don't waste tuning time on agents you already beat 6/6.
BENCHMARK_OPPONENTS = [
    "greedy_eval_agent",
    "minimax_depth2_agent",
    "minimax_depth3_agent",
    "minimax_agent",
]

# Optional: compare candidate against the original weights using randomized openings.
# This is useful but noisy.
USE_RANDOM_OPENING_SELFPLAY = False

# For each candidate weight vector:
# 1 pair = candidate red + candidate blue against each opponent.
NUM_PAIRS_PER_OPPONENT = 2
NUM_RANDOM_OPENING_SELFPLAY_PAIRS = 1

# Stop conditions.
MAX_CANDIDATES = 30
TIME_BUDGET_MINUTES = 240  # change to e.g. 120 if you need laptop time

# Real assignment limit.
PLAYER_TIME_LIMIT_SECONDS = 180.0

# Fitness.
WIN_SCORE = 3.0
DRAW_SCORE = -0.5
LOSS_SCORE = -4.0
ERROR_SCORE = -20.0

# Tiny duration penalty so equally scoring candidates prefer faster games.
DURATION_PENALTY_PER_SECOND = 0.0005

RESULTS_DIR = Path("tuning_results")
CSV_PATH = RESULTS_DIR / "weight_tuning_random_search2.csv"
TXT_PATH = RESULTS_DIR / "weight_tuning_random_search_report2.txt"
BEST_JSON_PATH = RESULTS_DIR / "best_weights2.json"
BEST_PY_PATH = RESULTS_DIR / "best_weights_snippet2.py"


# ============================================================
# IMPORT HELPERS
# ============================================================

def load_agent_class(module_name: str):
    module = importlib.import_module(module_name)
    return module.Agent


# ============================================================
# PLAYER WRAPPER WITH WEIGHT INJECTION + TIME SIMULATION
# ============================================================

class TunedPlayer(Player):
    def __init__(
        self,
        color: PlayerColor,
        agent_cls,
        label: str,
        weights: Optional[dict] = None,
        random_placement: bool = False,
        seed: Optional[int] = None,
    ):
        super().__init__(color)
        self.agent = agent_cls(color)
        self.label = label

        if weights is not None and hasattr(self.agent, "_evaluation_weights"):
            self.agent._evaluation_weights = dict(weights)

        self.random_placement = random_placement
        self.rng = random.Random(seed)

        self.last_nodes = 0
        self.total_nodes = 0
        self.turns_played = 0

        # Simulated per-player time remaining.
        self.time_remaining = PLAYER_TIME_LIMIT_SECONDS

    async def action(self) -> Action:
        start = time.time()

        try:
            # Optional random placement wrapper.
            # Useful for testing robustness without changing the agent's play search.
            if self.random_placement and getattr(self.agent.board, "phase").value == 0:
                if hasattr(self.agent, "_get_placement_moves"):
                    moves = self.agent._get_placement_moves()
                    action = self.rng.choice(moves) if moves else None
                else:
                    action = self.agent.action(time_remaining=self.time_remaining)
            else:
                action = self.agent.action(time_remaining=self.time_remaining)

        finally:
            elapsed = time.time() - start
            self.time_remaining -= elapsed

        self.last_nodes = getattr(self.agent, "nodes_explored", 0)
        self.total_nodes += self.last_nodes
        self.turns_played += 1

        if self.time_remaining < -0.01:
            raise TimeoutError(
                f"{self.label} exceeded simulated 180s player clock "
                f"by {-self.time_remaining:.3f}s"
            )

        return action

    async def update(self, color: PlayerColor, action: Action):
        self.agent.update(color, action)

    def __str__(self):
        return f"{self.label}-{self.color.name}"


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class GameResult:
    candidate_id: int
    game_id: int
    seed: int
    matchup: str
    candidate_colour: str
    candidate_result: str
    winner_label: str
    winner_colour: str
    duration_seconds: float
    candidate_time_remaining: float
    opponent_time_remaining: float
    error: str


@dataclass
class CandidateResult:
    candidate_id: int
    weights: dict
    fitness: float
    wins: int
    losses: int
    draws: int
    errors: int
    games: int
    duration_seconds: float


# ============================================================
# LOGGING
# ============================================================

def log(message: str = ""):
    RESULTS_DIR.mkdir(exist_ok=True)
    with TXT_PATH.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def write_candidate_csv(rows: list[CandidateResult]):
    RESULTS_DIR.mkdir(exist_ok=True)

    fieldnames = [
        "candidate_id",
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

        for r in rows:
            row = {
                "candidate_id": r.candidate_id,
                "fitness": f"{r.fitness:.4f}",
                "wins": r.wins,
                "losses": r.losses,
                "draws": r.draws,
                "errors": r.errors,
                "games": r.games,
                "duration_seconds": f"{r.duration_seconds:.3f}",
            }
            row.update({k: f"{v:.6f}" for k, v in r.weights.items()})
            writer.writerow(row)


def save_best(weights: dict):
    RESULTS_DIR.mkdir(exist_ok=True)

    BEST_JSON_PATH.write_text(
        json.dumps(weights, indent=2),
        encoding="utf-8",
    )

    snippet = "OPTIMAL_WEIGHTS = " + json.dumps(weights, indent=4) + "\n"
    BEST_PY_PATH.write_text(snippet, encoding="utf-8")


# ============================================================
# WEIGHT GENERATION
# ============================================================

def random_weights() -> dict:
    return {
        key: random.uniform(low, high)
        for key, (low, high) in WEIGHT_RANGES.items()
    }


def mutate_weights(parent: dict, strength: float = 0.15) -> dict:
    """
    Stochastic hill-climbing mutation.
    Mutates current best weights by +/- roughly strength.
    """
    child = {}

    for key, value in parent.items():
        low, high = WEIGHT_RANGES[key]

        # Multiplicative mutation.
        factor = random.uniform(1.0 - strength, 1.0 + strength)
        new_value = value * factor

        # Small chance of broader exploration for one weight.
        if random.random() < 0.15:
            new_value = random.uniform(low, high)

        child[key] = max(low, min(high, new_value))

    return child


# ============================================================
# GAME RUNNER
# ============================================================

async def play_game(
    candidate_id: int,
    game_id: int,
    seed: int,
    candidate_weights: dict,
    opponent_module: str,
    candidate_as_red: bool,
    opponent_weights: Optional[dict] = None,
    random_placement: bool = False,
) -> GameResult:
    random.seed(seed)

    target_cls = load_agent_class(TARGET_AGENT_MODULE)
    opponent_cls = load_agent_class(opponent_module)

    candidate_label = f"candidate_{candidate_id}"
    opponent_label = opponent_module

    if candidate_as_red:
        red_player = TunedPlayer(
            PlayerColor.RED,
            target_cls,
            candidate_label,
            weights=candidate_weights,
            random_placement=random_placement,
            seed=seed + 1,
        )
        blue_player = TunedPlayer(
            PlayerColor.BLUE,
            opponent_cls,
            opponent_label,
            weights=opponent_weights,
            random_placement=random_placement,
            seed=seed + 2,
        )
        candidate_colour = "RED"
        candidate_player = red_player
        opponent_player = blue_player
    else:
        red_player = TunedPlayer(
            PlayerColor.RED,
            opponent_cls,
            opponent_label,
            weights=opponent_weights,
            random_placement=random_placement,
            seed=seed + 1,
        )
        blue_player = TunedPlayer(
            PlayerColor.BLUE,
            target_cls,
            candidate_label,
            weights=candidate_weights,
            random_placement=random_placement,
            seed=seed + 2,
        )
        candidate_colour = "BLUE"
        candidate_player = blue_player
        opponent_player = red_player

    start = time.time()
    error = ""

    try:
        winner = await run_game(
            players=[red_player, blue_player],
            event_handlers=[],
        )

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
        candidate_result = "DRAW"
    elif winner_label == "ERROR":
        candidate_result = "ERROR"
    elif winner_label == candidate_label:
        candidate_result = "WIN"
    else:
        candidate_result = "LOSS"

    return GameResult(
        candidate_id=candidate_id,
        game_id=game_id,
        seed=seed,
        matchup=f"{TARGET_AGENT_MODULE} vs {opponent_module}",
        candidate_colour=candidate_colour,
        candidate_result=candidate_result,
        winner_label=winner_label,
        winner_colour=winner_colour,
        duration_seconds=duration,
        candidate_time_remaining=candidate_player.time_remaining,
        opponent_time_remaining=opponent_player.time_remaining,
        error=error,
    )


# ============================================================
# FITNESS EVALUATION
# ============================================================

def score_result(result: GameResult) -> float:
    if result.candidate_result == "WIN":
        score = WIN_SCORE
    elif result.candidate_result == "DRAW":
        score = DRAW_SCORE
    elif result.candidate_result == "LOSS":
        score = LOSS_SCORE
    else:
        score = ERROR_SCORE

    score -= result.duration_seconds * DURATION_PENALTY_PER_SECOND
    return score


async def evaluate_candidate(candidate_id: int, weights: dict) -> CandidateResult:
    game_id = 1
    game_results: list[GameResult] = []

    start = time.time()

    log()
    log("=" * 80)
    log(f"EVALUATING CANDIDATE {candidate_id}")
    log(json.dumps(weights, indent=2))
    log("=" * 80)

    # 1. Benchmark against selected opponents.
    for opponent in BENCHMARK_OPPONENTS:
        for pair in range(1, NUM_PAIRS_PER_OPPONENT + 1):
            for candidate_as_red in (True, False):
                seed = (
                    10_000_000
                    + candidate_id * 100_000
                    + BENCHMARK_OPPONENTS.index(opponent) * 10_000
                    + pair * 10
                    + (0 if candidate_as_red else 1)
                )

                result = await play_game(
                    candidate_id=candidate_id,
                    game_id=game_id,
                    seed=seed,
                    candidate_weights=weights,
                    opponent_module=opponent,
                    candidate_as_red=candidate_as_red,
                    random_placement=False,
                )

                game_results.append(result)
                log(
                    f"Game {game_id:02d} vs {opponent:<24} "
                    f"{result.candidate_colour:<4} "
                    f"{result.candidate_result:<5} "
                    f"winner={result.winner_label:<20} "
                    f"dur={result.duration_seconds:.1f}s "
                    f"time_left={result.candidate_time_remaining:.1f}s"
                )

                if result.error:
                    log("ERROR:")
                    log(result.error)

                game_id += 1

    # 2. Optional randomized-opening self-play against baseline weights.
    # Candidate uses tested weights, opponent uses BASE_WEIGHTS.
    if USE_RANDOM_OPENING_SELFPLAY:
        for pair in range(1, NUM_RANDOM_OPENING_SELFPLAY_PAIRS + 1):
            for candidate_as_red in (True, False):
                seed = (
                    20_000_000
                    + candidate_id * 100_000
                    + pair * 10
                    + (0 if candidate_as_red else 1)
                )

                result = await play_game(
                    candidate_id=candidate_id,
                    game_id=game_id,
                    seed=seed,
                    candidate_weights=weights,
                    opponent_module=TARGET_AGENT_MODULE,
                    opponent_weights=BASE_WEIGHTS,
                    candidate_as_red=candidate_as_red,
                    random_placement=True,
                )

                game_results.append(result)
                log(
                    f"Game {game_id:02d} random-opening selfplay "
                    f"{result.candidate_colour:<4} "
                    f"{result.candidate_result:<5} "
                    f"winner={result.winner_label:<20} "
                    f"dur={result.duration_seconds:.1f}s "
                    f"time_left={result.candidate_time_remaining:.1f}s"
                )

                if result.error:
                    log("ERROR:")
                    log(result.error)

                game_id += 1

    fitness = sum(score_result(r) for r in game_results)

    wins = sum(1 for r in game_results if r.candidate_result == "WIN")
    losses = sum(1 for r in game_results if r.candidate_result == "LOSS")
    draws = sum(1 for r in game_results if r.candidate_result == "DRAW")
    errors = sum(1 for r in game_results if r.candidate_result == "ERROR")
    duration = time.time() - start

    summary = CandidateResult(
        candidate_id=candidate_id,
        weights=weights,
        fitness=fitness,
        wins=wins,
        losses=losses,
        draws=draws,
        errors=errors,
        games=len(game_results),
        duration_seconds=duration,
    )

    log("-" * 80)
    log(
        f"Candidate {candidate_id} summary: "
        f"fitness={fitness:.3f}, W={wins}, L={losses}, D={draws}, "
        f"E={errors}, duration={duration:.1f}s"
    )
    log("-" * 80)

    return summary


# ============================================================
# SEARCH LOOP
# ============================================================

async def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    TXT_PATH.write_text("WEIGHT TUNING RANDOM SEARCH / HILL CLIMBING REPORT\n", encoding="utf-8")

    random.seed(12345)

    all_results: list[CandidateResult] = []

    log(f"Target agent: {TARGET_AGENT_MODULE}")
    log(f"Opponents: {BENCHMARK_OPPONENTS}")
    log(f"Use random-opening selfplay: {USE_RANDOM_OPENING_SELFPLAY}")
    log(f"Max candidates: {MAX_CANDIDATES}")
    log(f"Time budget minutes: {TIME_BUDGET_MINUTES}")
    log("=" * 80)

    global_start = time.time()

    # Candidate 0: baseline.
    best = await evaluate_candidate(0, dict(BASE_WEIGHTS))
    all_results.append(best)
    write_candidate_csv(all_results)
    save_best(best.weights)

    log()
    log(f"Initial best: candidate 0 fitness={best.fitness:.3f}")

    candidate_id = 1

    while candidate_id <= MAX_CANDIDATES:
        elapsed_minutes = (time.time() - global_start) / 60.0
        if elapsed_minutes >= TIME_BUDGET_MINUTES:
            break

        # Mix random search and hill climbing.
        if random.random() < 0.85:
            # Hill-climb around current best.
            weights = mutate_weights(best.weights, strength=0.12)
            mode = "mutate_best"
        else:
            # Fresh random sample.
            weights = random_weights()
            mode = "random_sample"

        log()
        log(f"Generating candidate {candidate_id} using {mode}")

        result = await evaluate_candidate(candidate_id, weights)
        all_results.append(result)

        if (
            result.fitness > best.fitness
            and result.errors == 0
            and result.losses == 0
        ):
            best = result
            save_best(best.weights)
            log()
            log("NEW BEST FOUND")
            log(f"candidate={best.candidate_id}, fitness={best.fitness:.3f}")
            log(json.dumps(best.weights, indent=2))

        write_candidate_csv(all_results)

        candidate_id += 1

    log()
    log("#" * 80)
    log("FINAL BEST WEIGHTS")
    log("#" * 80)
    log(f"Best candidate: {best.candidate_id}")
    log(f"Fitness: {best.fitness:.3f}")
    log(f"W={best.wins}, L={best.losses}, D={best.draws}, E={best.errors}")
    log(json.dumps(best.weights, indent=2))
    log(f"Saved JSON: {BEST_JSON_PATH}")
    log(f"Saved Python snippet: {BEST_PY_PATH}")

    print("\nBest weights:")
    print(json.dumps(best.weights, indent=2))
    print(f"\nSaved to {BEST_JSON_PATH}")
    print(f"Report: {TXT_PATH}")
    print(f"CSV: {CSV_PATH}")


if __name__ == "__main__":
    asyncio.run(main())