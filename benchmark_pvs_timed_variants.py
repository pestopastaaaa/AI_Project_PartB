import asyncio
import csv
import importlib
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from referee_modified.game import Player, PlayerColor, Action
from referee_modified.run import run_game


RESULTS_DIR = Path("benchmark_results")
CSV_PATH = RESULTS_DIR / "pvs_timed_variant_benchmark.csv"
TXT_PATH = RESULTS_DIR / "pvs_timed_variant_benchmark_report.txt"

# Compare your current best baseline against the two PVS versions.
CANDIDATE_AGENTS = [
    "agent_negamax_placement",
    "agent_pvs_full_window",
    "agent_pvs_aspiration_timed",
]

# Change this list depending on how long you want the run to be.
BENCHMARK_OPPONENTS = [
    "weighted_random_tactical_agent",
    "greedy_eval_agent",
    "minimax_depth2_agent",
    "minimax_depth3_agent",
]

NUM_PAIRS_PER_MATCHUP = 3


def load_agent_class(module_name: str):
    module = importlib.import_module(module_name)
    return module.Agent


class TestPlayer(Player):
    def __init__(self, color: PlayerColor, agent_cls, label: str):
        super().__init__(color)
        self.agent = agent_cls(color)
        self.label = label
        self.last_nodes = 0
        self.total_nodes = 0
        self.turns_played = 0

    async def action(self) -> Action:
        action = self.agent.action()
        self.last_nodes = getattr(self.agent, "nodes_explored", 0)
        self.total_nodes += self.last_nodes
        self.turns_played += 1
        return action

    async def update(self, color: PlayerColor, action: Action):
        self.agent.update(color, action)

    def __str__(self):
        return f"{self.label}-{self.color.name}"


@dataclass
class GameResult:
    game_num: int
    matchup: str
    pair_num: int
    candidate_module: str
    opponent_module: str
    red_label: str
    blue_label: str
    winner_label: str
    winner_colour: str
    candidate_colour: str
    candidate_result: str
    duration_seconds: float
    red_total_nodes: int
    blue_total_nodes: int
    red_turns_played: int
    blue_turns_played: int
    red_avg_nodes_per_turn: float
    blue_avg_nodes_per_turn: float
    error: str


def log(message: str = ""):
    RESULTS_DIR.mkdir(exist_ok=True)
    with TXT_PATH.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def write_csv(results: list[GameResult]):
    RESULTS_DIR.mkdir(exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(GameResult.__dataclass_fields__.keys()))
        writer.writeheader()
        for r in results:
            row = r.__dict__.copy()
            row["duration_seconds"] = f"{r.duration_seconds:.3f}"
            row["red_avg_nodes_per_turn"] = f"{r.red_avg_nodes_per_turn:.3f}"
            row["blue_avg_nodes_per_turn"] = f"{r.blue_avg_nodes_per_turn:.3f}"
            writer.writerow(row)


def log_game_result(result: GameResult):
    log()
    log("-" * 80)
    log(f"Game {result.game_num}")
    log(f"Matchup:              {result.matchup}")
    log(f"Pair:                 {result.pair_num}")
    log(f"RED:                  {result.red_label}")
    log(f"BLUE:                 {result.blue_label}")
    log(f"Winner:               {result.winner_label}")
    log(f"Winner colour:        {result.winner_colour}")
    log(f"Candidate colour:     {result.candidate_colour}")
    log(f"Candidate result:     {result.candidate_result}")
    log(f"Duration:             {result.duration_seconds:.2f}s")
    log(f"RED total nodes:      {result.red_total_nodes}")
    log(f"BLUE total nodes:     {result.blue_total_nodes}")
    log(f"RED turns played:     {result.red_turns_played}")
    log(f"BLUE turns played:    {result.blue_turns_played}")
    log(f"RED avg nodes/turn:   {result.red_avg_nodes_per_turn:.2f}")
    log(f"BLUE avg nodes/turn:  {result.blue_avg_nodes_per_turn:.2f}")
    if result.error:
        log("ERROR:")
        log(result.error)
    log("-" * 80)


async def play_one_game(game_num, matchup, pair_num, candidate_module, opponent_module, candidate_as_red):
    candidate_cls = load_agent_class(candidate_module)
    opponent_cls = load_agent_class(opponent_module)

    if candidate_as_red:
        red_player = TestPlayer(PlayerColor.RED, candidate_cls, candidate_module)
        blue_player = TestPlayer(PlayerColor.BLUE, opponent_cls, opponent_module)
        candidate_colour = "RED"
    else:
        red_player = TestPlayer(PlayerColor.RED, opponent_cls, opponent_module)
        blue_player = TestPlayer(PlayerColor.BLUE, candidate_cls, candidate_module)
        candidate_colour = "BLUE"

    log()
    log("=" * 80)
    log(f"STARTING GAME {game_num}")
    log(f"Matchup: {matchup}")
    log(f"Pair: {pair_num}")
    log(f"RED={red_player.label}")
    log(f"BLUE={blue_player.label}")
    log("=" * 80)

    start = time.time()
    error = ""

    try:
        winner = await run_game(players=[red_player, blue_player], event_handlers=[])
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
    elif winner_label == candidate_module:
        candidate_result = "WIN"
    else:
        candidate_result = "LOSS"

    red_avg = red_player.total_nodes / red_player.turns_played if red_player.turns_played else 0.0
    blue_avg = blue_player.total_nodes / blue_player.turns_played if blue_player.turns_played else 0.0

    result = GameResult(
        game_num=game_num,
        matchup=matchup,
        pair_num=pair_num,
        candidate_module=candidate_module,
        opponent_module=opponent_module,
        red_label=red_player.label,
        blue_label=blue_player.label,
        winner_label=winner_label,
        winner_colour=winner_colour,
        candidate_colour=candidate_colour,
        candidate_result=candidate_result,
        duration_seconds=duration,
        red_total_nodes=red_player.total_nodes,
        blue_total_nodes=blue_player.total_nodes,
        red_turns_played=red_player.turns_played,
        blue_turns_played=blue_player.turns_played,
        red_avg_nodes_per_turn=red_avg,
        blue_avg_nodes_per_turn=blue_avg,
        error=error,
    )
    log_game_result(result)
    return result


def summarize_all(results: list[GameResult]):
    log()
    log("#" * 80)
    log("FINAL PVS VARIANT BENCHMARK SUMMARY")
    log("#" * 80)

    for candidate in CANDIDATE_AGENTS:
        subset = [r for r in results if r.candidate_module == candidate]
        if not subset:
            continue
        wins = sum(r.candidate_result == "WIN" for r in subset)
        losses = sum(r.candidate_result == "LOSS" for r in subset)
        draws = sum(r.candidate_result == "DRAW" for r in subset)
        errors = sum(r.candidate_result == "ERROR" for r in subset)
        total = len(subset)
        log()
        log("-" * 80)
        log(f"Candidate:              {candidate}")
        log(f"Total games:            {total}")
        log(f"Wins:                   {wins}")
        log(f"Losses:                 {losses}")
        log(f"Draws:                  {draws}")
        log(f"Errors:                 {errors}")
        log(f"Win rate:               {wins / total if total else 0:.3f}")
        log("-" * 80)

        for opponent in BENCHMARK_OPPONENTS:
            opp_subset = [r for r in subset if r.opponent_module == opponent]
            if not opp_subset:
                continue
            sw = sum(r.candidate_result == "WIN" for r in opp_subset)
            sl = sum(r.candidate_result == "LOSS" for r in opp_subset)
            sd = sum(r.candidate_result == "DRAW" for r in opp_subset)
            se = sum(r.candidate_result == "ERROR" for r in opp_subset)
            log(f"  vs {opponent:<32} W={sw:<3} L={sl:<3} D={sd:<3} E={se:<3}")

    log()
    log(f"CSV saved to: {CSV_PATH}")
    log(f"TXT saved to: {TXT_PATH}")
    log("#" * 80)


async def run_benchmark():
    results = []
    game_num = 1
    for candidate in CANDIDATE_AGENTS:
        for opponent in BENCHMARK_OPPONENTS:
            matchup = f"{candidate} vs {opponent}"
            log()
            log("#" * 80)
            log(f"NEW MATCHUP: {matchup}")
            log(f"Pairs: {NUM_PAIRS_PER_MATCHUP}")
            log("#" * 80)
            for pair_num in range(1, NUM_PAIRS_PER_MATCHUP + 1):
                for candidate_as_red in (True, False):
                    result = await play_one_game(
                        game_num,
                        matchup,
                        pair_num,
                        candidate,
                        opponent,
                        candidate_as_red,
                    )
                    results.append(result)
                    write_csv(results)
                    game_num += 1
    summarize_all(results)
    write_csv(results)


async def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    TXT_PATH.write_text("PVS VARIANT TIMED BENCHMARK REPORT\n", encoding="utf-8")
    log("=" * 80)
    log(f"Candidates: {', '.join(CANDIDATE_AGENTS)}")
    log(f"Opponents:  {', '.join(BENCHMARK_OPPONENTS)}")
    log(f"Pairs per matchup: {NUM_PAIRS_PER_MATCHUP}")
    log("=" * 80)
    await run_benchmark()


if __name__ == "__main__":
    asyncio.run(main())
