import asyncio
import csv
import time
from dataclasses import dataclass
from pathlib import Path

from referee_modified.game import Player, PlayerColor, Action
from referee_modified.run import run_game

from agent_negamax import Agent as NegamaxAgent


RESULTS_DIR = Path("benchmark_results")
CSV_PATH = RESULTS_DIR / "negamax_selfplay_fixed_depth=3.csv"
TXT_PATH = RESULTS_DIR / "negamax_selfplay_fixed_depth=3_report.txt"


class TestPlayer(Player):
    """
    Wrapper that lets us run your Agent class directly with referee.run.run_game().
    This is NOT part of agent_negamax itself.
    """

    def __init__(self, color: PlayerColor, agent_cls, label: str):
        super().__init__(color)
        self.agent = agent_cls(color)
        self.label = label

        self.last_nodes = 0
        self.total_nodes = 0
        self.turns_played = 0

    async def action(self) -> Action:
        action = self.agent.action()

        # Pull stats from your agent if they exist.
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
    winner_colour: str
    winner_label: str
    duration_seconds: float

    red_last_nodes: int
    blue_last_nodes: int

    red_total_nodes: int
    blue_total_nodes: int

    red_turns_played: int
    blue_turns_played: int

    red_avg_nodes_per_turn: float
    blue_avg_nodes_per_turn: float


def log(message: str = ""):
    RESULTS_DIR.mkdir(exist_ok=True)
    with TXT_PATH.open("a") as f:
        f.write(message + "\n")


async def play_one_game(game_num: int) -> GameResult:
    red_player = TestPlayer(
        PlayerColor.RED,
        NegamaxAgent,
        label="NEGAMAX_RED",
    )

    blue_player = TestPlayer(
        PlayerColor.BLUE,
        NegamaxAgent,
        label="NEGAMAX_BLUE",
    )

    log()
    log("=" * 70)
    log(f"Self-play Game {game_num}")
    log("RED=NEGAMAX, BLUE=NEGAMAX")
    log("=" * 70)

    start = time.time()

    winner = await run_game(
        players=[red_player, blue_player],
        event_handlers=[],
    )

    duration = time.time() - start

    if winner is None:
        winner_colour = "DRAW"
        winner_label = "DRAW"
    else:
        winner_colour = winner.color.name
        winner_label = winner.label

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
        winner_colour=winner_colour,
        winner_label=winner_label,
        duration_seconds=duration,

        red_last_nodes=red_player.last_nodes,
        blue_last_nodes=blue_player.last_nodes,

        red_total_nodes=red_player.total_nodes,
        blue_total_nodes=blue_player.total_nodes,

        red_turns_played=red_player.turns_played,
        blue_turns_played=blue_player.turns_played,

        red_avg_nodes_per_turn=red_avg_nodes,
        blue_avg_nodes_per_turn=blue_avg_nodes,
    )

    log_result(result)

    return result


def log_result(result: GameResult):
    log(f"Winner colour:          {result.winner_colour}")
    log(f"Winner label:           {result.winner_label}")
    log(f"Duration:               {result.duration_seconds:.2f}s")
    log()
    log(f"RED last-turn nodes:    {result.red_last_nodes}")
    log(f"BLUE last-turn nodes:   {result.blue_last_nodes}")
    log()
    log(f"RED total nodes:        {result.red_total_nodes}")
    log(f"BLUE total nodes:       {result.blue_total_nodes}")
    log()
    log(f"RED turns played:       {result.red_turns_played}")
    log(f"BLUE turns played:      {result.blue_turns_played}")
    log()
    log(f"RED avg nodes/turn:     {result.red_avg_nodes_per_turn:.2f}")
    log(f"BLUE avg nodes/turn:    {result.blue_avg_nodes_per_turn:.2f}")


def write_csv(results: list[GameResult]):
    RESULTS_DIR.mkdir(exist_ok=True)

    with CSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "game_num",
                "winner_colour",
                "winner_label",
                "duration_seconds",
                "red_last_nodes",
                "blue_last_nodes",
                "red_total_nodes",
                "blue_total_nodes",
                "red_turns_played",
                "blue_turns_played",
                "red_avg_nodes_per_turn",
                "blue_avg_nodes_per_turn",
            ],
        )

        writer.writeheader()

        for r in results:
            writer.writerow({
                "game_num": r.game_num,
                "winner_colour": r.winner_colour,
                "winner_label": r.winner_label,
                "duration_seconds": f"{r.duration_seconds:.3f}",
                "red_last_nodes": r.red_last_nodes,
                "blue_last_nodes": r.blue_last_nodes,
                "red_total_nodes": r.red_total_nodes,
                "blue_total_nodes": r.blue_total_nodes,
                "red_turns_played": r.red_turns_played,
                "blue_turns_played": r.blue_turns_played,
                "red_avg_nodes_per_turn": f"{r.red_avg_nodes_per_turn:.3f}",
                "blue_avg_nodes_per_turn": f"{r.blue_avg_nodes_per_turn:.3f}",
            })


def log_summary(results: list[GameResult]):
    total = len(results)

    red_wins = sum(1 for r in results if r.winner_colour == "RED")
    blue_wins = sum(1 for r in results if r.winner_colour == "BLUE")
    draws = sum(1 for r in results if r.winner_colour == "DRAW")

    avg_duration = (
        sum(r.duration_seconds for r in results) / total
        if total > 0
        else 0.0
    )

    avg_red_nodes = (
        sum(r.red_avg_nodes_per_turn for r in results) / total
        if total > 0
        else 0.0
    )

    avg_blue_nodes = (
        sum(r.blue_avg_nodes_per_turn for r in results) / total
        if total > 0
        else 0.0
    )

    log()
    log("=" * 70)
    log("CURRENT SUMMARY")
    log("=" * 70)
    log(f"Total games:              {total}")
    log(f"RED wins:                 {red_wins}")
    log(f"BLUE wins:                {blue_wins}")
    log(f"Draws:                    {draws}")
    log(f"Average duration:         {avg_duration:.2f}s")
    log(f"Avg RED nodes/turn:       {avg_red_nodes:.2f}")
    log(f"Avg BLUE nodes/turn:      {avg_blue_nodes:.2f}")
    log(f"CSV saved to:             {CSV_PATH}")
    log(f"TXT saved to:             {TXT_PATH}")
    log("=" * 70)


async def run_benchmark(num_games: int = 5):
    results: list[GameResult] = []

    for game_num in range(1, num_games + 1):
        result = await play_one_game(game_num)
        results.append(result)

        write_csv(results)
        log_summary(results)

    return results


async def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    TXT_PATH.write_text("NEGAMAX SELF-PLAY FIXED-DEPTH = 3 DETERMINISM REPORT\n")
    log("=" * 70)

    # Start with 3 or 5 because self-play may take longer than vs random.
    results = await run_benchmark(num_games=5)

    log()
    log("FINAL RESULTS")
    log_summary(results)

    write_csv(results)


if __name__ == "__main__":
    asyncio.run(main())