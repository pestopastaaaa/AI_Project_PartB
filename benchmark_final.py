import asyncio
import csv
import importlib
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from referee.game import Player, PlayerColor, Action
from referee.run import run_game


RESULTS_DIR = Path("benchmark_results")
CSV_PATH = RESULTS_DIR / "benchmark_final.csv"
TXT_PATH = RESULTS_DIR / "benchmark_final.txt"


CANDIDATE_AGENTS = [
    "agent_pvs_aspiration_timed_drawaware",
    "agent_negamax_placement",
    "agent_pvs_aspiration_timed",
]

MINIMAX_OPPONENTS = [
    "greedy_eval_agent",
    "weighted_random_tactical_agent",
    "weighted_random_capture_agent",
    "greedy_material_agent",
    "greedy_capture_agent",
    "minimax_agent",
    "minimax_depth2_agent",
    "minimax_depth3_agent",
]

NUM_PAIRS_PER_MATCHUP = 2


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
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "game_num",
                "matchup",
                "pair_num",
                "candidate_module",
                "opponent_module",
                "red_label",
                "blue_label",
                "winner_label",
                "winner_colour",
                "candidate_colour",
                "candidate_result",
                "duration_seconds",
                "red_total_nodes",
                "blue_total_nodes",
                "red_turns_played",
                "blue_turns_played",
                "red_avg_nodes_per_turn",
                "blue_avg_nodes_per_turn",
                "error",
            ],
        )

        writer.writeheader()

        for r in results:
            writer.writerow({
                "game_num": r.game_num,
                "matchup": r.matchup,
                "pair_num": r.pair_num,
                "candidate_module": r.candidate_module,
                "opponent_module": r.opponent_module,
                "red_label": r.red_label,
                "blue_label": r.blue_label,
                "winner_label": r.winner_label,
                "winner_colour": r.winner_colour,
                "candidate_colour": r.candidate_colour,
                "candidate_result": r.candidate_result,
                "duration_seconds": f"{r.duration_seconds:.3f}",
                "red_total_nodes": r.red_total_nodes,
                "blue_total_nodes": r.blue_total_nodes,
                "red_turns_played": r.red_turns_played,
                "blue_turns_played": r.blue_turns_played,
                "red_avg_nodes_per_turn": f"{r.red_avg_nodes_per_turn:.3f}",
                "blue_avg_nodes_per_turn": f"{r.blue_avg_nodes_per_turn:.3f}",
                "error": r.error,
            })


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
    log()
    log(f"RED total nodes:      {result.red_total_nodes}")
    log(f"BLUE total nodes:     {result.blue_total_nodes}")
    log(f"RED turns played:     {result.red_turns_played}")
    log(f"BLUE turns played:    {result.blue_turns_played}")
    log(f"RED avg nodes/turn:   {result.red_avg_nodes_per_turn:.2f}")
    log(f"BLUE avg nodes/turn:  {result.blue_avg_nodes_per_turn:.2f}")

    if result.error:
        log()
        log("ERROR:")
        log(result.error)

    log("-" * 80)


async def play_one_game(
    game_num: int,
    matchup: str,
    pair_num: int,
    candidate_module: str,
    opponent_module: str,
    candidate_as_red: bool,
) -> GameResult:
    candidate_cls = load_agent_class(candidate_module)
    opponent_cls = load_agent_class(opponent_module)

    candidate_label = candidate_module
    opponent_label = opponent_module

    if candidate_as_red:
        red_player = TestPlayer(PlayerColor.RED, candidate_cls, candidate_label)
        blue_player = TestPlayer(PlayerColor.BLUE, opponent_cls, opponent_label)
        candidate_colour = "RED"
    else:
        red_player = TestPlayer(PlayerColor.RED, opponent_cls, opponent_label)
        blue_player = TestPlayer(PlayerColor.BLUE, candidate_cls, candidate_label)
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

    red_avg_nodes = (
        red_player.total_nodes / red_player.turns_played
        if red_player.turns_played > 0
        else 0.0
    )

    blue_avg_nodes = (
        blue_player.total_nodes / blue_player.turns_played
        if blue_player.turns_played > 0
        else 0.0
    )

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

        red_avg_nodes_per_turn=red_avg_nodes,
        blue_avg_nodes_per_turn=blue_avg_nodes,

        error=error,
    )

    log_game_result(result)

    return result


def summarize_matchup(results: list[GameResult], candidate_module: str, opponent_module: str):
    subset = [
        r for r in results
        if r.candidate_module == candidate_module
        and r.opponent_module == opponent_module
    ]

    if not subset:
        return

    total = len(subset)
    wins = sum(1 for r in subset if r.candidate_result == "WIN")
    losses = sum(1 for r in subset if r.candidate_result == "LOSS")
    draws = sum(1 for r in subset if r.candidate_result == "DRAW")
    errors = sum(1 for r in subset if r.candidate_result == "ERROR")

    red_games = [r for r in subset if r.candidate_colour == "RED"]
    blue_games = [r for r in subset if r.candidate_colour == "BLUE"]

    red_wins = sum(1 for r in red_games if r.candidate_result == "WIN")
    blue_wins = sum(1 for r in blue_games if r.candidate_result == "WIN")

    avg_duration = sum(r.duration_seconds for r in subset) / total

    log()
    log("=" * 80)
    log("MATCHUP SUMMARY")
    log("=" * 80)
    log(f"Candidate:              {candidate_module}")
    log(f"Opponent:               {opponent_module}")
    log(f"Games:                  {total}")
    log(f"Wins:                   {wins}")
    log(f"Losses:                 {losses}")
    log(f"Draws:                  {draws}")
    log(f"Errors:                 {errors}")
    log(f"Candidate RED wins:     {red_wins}/{len(red_games)}")
    log(f"Candidate BLUE wins:    {blue_wins}/{len(blue_games)}")
    log(f"Average duration:       {avg_duration:.2f}s")
    log("=" * 80)


def summarize_all(results: list[GameResult]):
    log()
    log()
    log("#" * 80)
    log("FINAL PVS VS FIXED-DEPTH MINIMAX BENCHMARK SUMMARY")
    log("#" * 80)

    for candidate in CANDIDATE_AGENTS:
        subset = [
            r for r in results
            if r.candidate_module == candidate
        ]

        if not subset:
            continue

        total = len(subset)
        wins = sum(1 for r in subset if r.candidate_result == "WIN")
        losses = sum(1 for r in subset if r.candidate_result == "LOSS")
        draws = sum(1 for r in subset if r.candidate_result == "DRAW")
        errors = sum(1 for r in subset if r.candidate_result == "ERROR")

        win_rate = wins / total if total > 0 else 0.0
        non_draw_win_rate = wins / (wins + losses) if (wins + losses) > 0 else 0.0

        log()
        log("-" * 80)
        log(f"Candidate:              {candidate}")
        log(f"Total games:            {total}")
        log(f"Wins:                   {wins}")
        log(f"Losses:                 {losses}")
        log(f"Draws:                  {draws}")
        log(f"Errors:                 {errors}")
        log(f"Win rate:               {win_rate:.3f}")
        log(f"Non-draw win rate:      {non_draw_win_rate:.3f}")
        log("-" * 80)

        for opponent in MINIMAX_OPPONENTS:
            opp_subset = [
                r for r in subset
                if r.opponent_module == opponent
            ]

            if not opp_subset:
                continue

            sw = sum(1 for r in opp_subset if r.candidate_result == "WIN")
            sl = sum(1 for r in opp_subset if r.candidate_result == "LOSS")
            sd = sum(1 for r in opp_subset if r.candidate_result == "DRAW")
            se = sum(1 for r in opp_subset if r.candidate_result == "ERROR")

            log(
                f"  vs {opponent:<24} "
                f"W={sw:<3} L={sl:<3} D={sd:<3} E={se:<3}"
            )

    log()
    log(f"CSV saved to: {CSV_PATH}")
    log(f"TXT saved to: {TXT_PATH}")
    log("#" * 80)


async def run_benchmark():
    results: list[GameResult] = []
    game_num = 1

    for candidate in CANDIDATE_AGENTS:
        for opponent in MINIMAX_OPPONENTS:
            matchup = f"{candidate} vs {opponent}"

            log()
            log()
            log("#" * 80)
            log(f"NEW MATCHUP: {matchup}")
            log(f"Pairs: {NUM_PAIRS_PER_MATCHUP}")
            log("#" * 80)

            for pair_num in range(1, NUM_PAIRS_PER_MATCHUP + 1):
                result = await play_one_game(
                    game_num=game_num,
                    matchup=matchup,
                    pair_num=pair_num,
                    candidate_module=candidate,
                    opponent_module=opponent,
                    candidate_as_red=True,
                )
                results.append(result)
                write_csv(results)
                game_num += 1

                result = await play_one_game(
                    game_num=game_num,
                    matchup=matchup,
                    pair_num=pair_num,
                    candidate_module=candidate,
                    opponent_module=opponent,
                    candidate_as_red=False,
                )
                results.append(result)
                write_csv(results)
                game_num += 1

            summarize_matchup(results, candidate, opponent)
            write_csv(results)

    summarize_all(results)
    write_csv(results)

    return results


async def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    TXT_PATH.write_text("PVS VS FIXED-DEPTH MINIMAX BENCHMARK SUITE REPORT\n", encoding="utf-8")
    log("=" * 80)
    log(f"Candidates: {', '.join(CANDIDATE_AGENTS)}")
    log(f"Fixed-depth minimax opponents: {', '.join(MINIMAX_OPPONENTS)}")
    log(f"Pairs per matchup: {NUM_PAIRS_PER_MATCHUP}")
    log("=" * 80)

    await run_benchmark()


if __name__ == "__main__":
    asyncio.run(main())