import asyncio
import csv
import time
from dataclasses import dataclass
from pathlib import Path

from referee_modified.game import Player, PlayerColor, Action
from referee_modified.run import run_game

from agent_negamax import Agent as NegamaxAgent
from random_agent import Agent as RandomAgent


RESULTS_DIR = Path("benchmark_results")
CSV_PATH = RESULTS_DIR / "negamax_vs_random.csv"
TXT_PATH = RESULTS_DIR / "negamax_vs_random_report.txt"


class TestPlayer(Player):
    def __init__(self, color: PlayerColor, agent_cls, label: str):
        super().__init__(color)
        self.agent = agent_cls(color)
        self.label = label
        self.last_nodes = 0

    async def action(self) -> Action:
        action = self.agent.action()
        self.last_nodes = getattr(self.agent, "nodes_explored", 0)
        return action

    async def update(self, color: PlayerColor, action: Action):
        self.agent.update(color, action)

    def __str__(self):
        return f"{self.label}-{self.color.name}"


@dataclass
class GameResult:
    game_num: int
    red_label: str
    blue_label: str
    winner_label: str
    negamax_colour: str
    negamax_result: str
    duration_seconds: float
    red_nodes_last_turn: int
    blue_nodes_last_turn: int


def log(message: str = ""):
    """
    Write output to the txt report file instead of printing to terminal.
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    with TXT_PATH.open("a") as f:
        f.write(message + "\n")


async def play_one_game(
    game_num: int,
    red_agent_cls,
    red_label: str,
    blue_agent_cls,
    blue_label: str,
) -> GameResult:
    red_player = TestPlayer(PlayerColor.RED, red_agent_cls, red_label)
    blue_player = TestPlayer(PlayerColor.BLUE, blue_agent_cls, blue_label)

    log()
    log("=" * 70)
    log(f"Game {game_num}")
    log(f"RED={red_label}, BLUE={blue_label}")
    log("=" * 70)

    start = time.time()

    winner = await run_game(
        players=[red_player, blue_player],
        event_handlers=[],
    )

    duration = time.time() - start

    if winner is None:
        winner_label = "DRAW"
    else:
        winner_label = winner.label

    if red_label == "NEGAMAX":
        negamax_colour = "RED"
    elif blue_label == "NEGAMAX":
        negamax_colour = "BLUE"
    else:
        negamax_colour = "NONE"

    if winner_label == "DRAW":
        negamax_result = "DRAW"
    elif winner_label == "NEGAMAX":
        negamax_result = "WIN"
    else:
        negamax_result = "LOSS"

    result = GameResult(
        game_num=game_num,
        red_label=red_label,
        blue_label=blue_label,
        winner_label=winner_label,
        negamax_colour=negamax_colour,
        negamax_result=negamax_result,
        duration_seconds=duration,
        red_nodes_last_turn=red_player.last_nodes,
        blue_nodes_last_turn=blue_player.last_nodes,
    )

    log_result(result)

    return result


def log_result(result: GameResult):
    log(
        f"Winner={result.winner_label}, "
        f"Negamax={result.negamax_colour}, "
        f"Result={result.negamax_result}, "
        f"Duration={result.duration_seconds:.2f}s"
    )
    log(
        f"Last-turn nodes -> RED: {result.red_nodes_last_turn}, "
        f"BLUE: {result.blue_nodes_last_turn}"
    )


def write_csv(results: list[GameResult]):
    RESULTS_DIR.mkdir(exist_ok=True)

    with CSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "game_num",
                "red_label",
                "blue_label",
                "winner_label",
                "negamax_colour",
                "negamax_result",
                "duration_seconds",
                "red_nodes_last_turn",
                "blue_nodes_last_turn",
            ],
        )

        writer.writeheader()

        for r in results:
            writer.writerow({
                "game_num": r.game_num,
                "red_label": r.red_label,
                "blue_label": r.blue_label,
                "winner_label": r.winner_label,
                "negamax_colour": r.negamax_colour,
                "negamax_result": r.negamax_result,
                "duration_seconds": f"{r.duration_seconds:.3f}",
                "red_nodes_last_turn": r.red_nodes_last_turn,
                "blue_nodes_last_turn": r.blue_nodes_last_turn,
            })


def log_summary(results: list[GameResult]):
    total = len(results)

    wins = sum(1 for r in results if r.negamax_result == "WIN")
    losses = sum(1 for r in results if r.negamax_result == "LOSS")
    draws = sum(1 for r in results if r.negamax_result == "DRAW")

    red_games = [r for r in results if r.negamax_colour == "RED"]
    blue_games = [r for r in results if r.negamax_colour == "BLUE"]

    red_wins = sum(1 for r in red_games if r.negamax_result == "WIN")
    blue_wins = sum(1 for r in blue_games if r.negamax_result == "WIN")

    avg_duration = (
        sum(r.duration_seconds for r in results) / total
        if total > 0
        else 0.0
    )

    log()
    log("=" * 70)
    log("CURRENT SUMMARY")
    log("=" * 70)
    log(f"Total games:        {total}")
    log(f"Negamax wins:       {wins}")
    log(f"Negamax losses:     {losses}")
    log(f"Draws:              {draws}")
    log(f"Negamax as RED:     {red_wins}/{len(red_games)} wins")
    log(f"Negamax as BLUE:    {blue_wins}/{len(blue_games)} wins")
    log(f"Average duration:   {avg_duration:.2f}s")
    log(f"CSV saved to:       {CSV_PATH}")
    log(f"TXT saved to:       {TXT_PATH}")
    log("=" * 70)


async def run_benchmark(num_pairs: int = 5):
    results: list[GameResult] = []
    game_num = 1

    for pair in range(1, num_pairs + 1):
        log()
        log("#" * 70)
        log(f"PAIR {pair}/{num_pairs}")
        log("#" * 70)

        result = await play_one_game(
            game_num=game_num,
            red_agent_cls=NegamaxAgent,
            red_label="NEGAMAX",
            blue_agent_cls=RandomAgent,
            blue_label="RANDOM",
        )
        results.append(result)
        write_csv(results)
        game_num += 1

        result = await play_one_game(
            game_num=game_num,
            red_agent_cls=RandomAgent,
            red_label="RANDOM",
            blue_agent_cls=NegamaxAgent,
            blue_label="NEGAMAX",
        )
        results.append(result)
        write_csv(results)
        game_num += 1

        log_summary(results)

    return results


async def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    # Clear old report at the start of each run.
    TXT_PATH.write_text("NEGAMAX VS RANDOM BENCHMARK REPORT\n")
    log("=" * 70)

    results = await run_benchmark(num_pairs=5)

    log()
    log("FINAL RESULTS")
    log_summary(results)

    write_csv(results)


if __name__ == "__main__":
    asyncio.run(main())