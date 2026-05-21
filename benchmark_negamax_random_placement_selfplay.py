import asyncio
import csv
import random
import time
from dataclasses import dataclass
from pathlib import Path

from referee_modified.game import Player, PlayerColor, Action
from referee_modified.run import run_game

from agent_negamax import Agent as NegamaxAgent


RESULTS_DIR = Path("benchmark_results")
CSV_PATH = RESULTS_DIR / "negamax_selfplay_random_placement.csv"
TXT_PATH = RESULTS_DIR / "negamax_selfplay_random_placement_report.txt"


class RandomPlacementTestPlayer(Player):
    """
    Wrapper around your NegamaxAgent.

    During placement phase:
        choose a random legal placement.

    During play phase:
        use your actual agent.action().
    """

    def __init__(self, color: PlayerColor, label: str, seed: int):
        super().__init__(color)
        self.agent = NegamaxAgent(color)
        self.label = label
        self.rng = random.Random(seed)

        self.last_nodes = 0
        self.total_nodes = 0
        self.turns_played = 0
        self.random_placements = 0

    async def action(self) -> Action:
        # Placement phase override
        if self.agent.board.phase.value == 0:
            moves = self.agent._get_placement_moves()
            action = self.rng.choice(moves)
            self.last_nodes = 0
            self.random_placements += 1
            return action

        # Normal negamax after placement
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
    seed: int
    winner_colour: str
    winner_label: str
    duration_seconds: float

    red_total_nodes: int
    blue_total_nodes: int

    red_turns_played: int
    blue_turns_played: int

    red_avg_nodes_per_turn: float
    blue_avg_nodes_per_turn: float

    red_random_placements: int
    blue_random_placements: int


def log(message: str = ""):
    RESULTS_DIR.mkdir(exist_ok=True)
    with TXT_PATH.open("a") as f:
        f.write(message + "\n")


async def play_one_game(game_num: int, seed: int) -> GameResult:
    red_player = RandomPlacementTestPlayer(
        PlayerColor.RED,
        label="NEGAMAX_RED_RANDOM_PLACEMENT",
        seed=seed * 2 + 1,
    )

    blue_player = RandomPlacementTestPlayer(
        PlayerColor.BLUE,
        label="NEGAMAX_BLUE_RANDOM_PLACEMENT",
        seed=seed * 2 + 2,
    )

    log()
    log("=" * 70)
    log(f"Random-placement self-play Game {game_num}")
    log(f"Seed: {seed}")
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
        seed=seed,
        winner_colour=winner_colour,
        winner_label=winner_label,
        duration_seconds=duration,

        red_total_nodes=red_player.total_nodes,
        blue_total_nodes=blue_player.total_nodes,

        red_turns_played=red_player.turns_played,
        blue_turns_played=blue_player.turns_played,

        red_avg_nodes_per_turn=red_avg_nodes,
        blue_avg_nodes_per_turn=blue_avg_nodes,

        red_random_placements=red_player.random_placements,
        blue_random_placements=blue_player.random_placements,
    )

    log_result(result)

    return result


def log_result(result: GameResult):
    log(f"Winner colour:              {result.winner_colour}")
    log(f"Winner label:               {result.winner_label}")
    log(f"Duration:                   {result.duration_seconds:.2f}s")
    log()
    log(f"RED total nodes:            {result.red_total_nodes}")
    log(f"BLUE total nodes:           {result.blue_total_nodes}")
    log()
    log(f"RED turns played:           {result.red_turns_played}")
    log(f"BLUE turns played:          {result.blue_turns_played}")
    log()
    log(f"RED avg nodes/turn:         {result.red_avg_nodes_per_turn:.2f}")
    log(f"BLUE avg nodes/turn:        {result.blue_avg_nodes_per_turn:.2f}")
    log()
    log(f"RED random placements:      {result.red_random_placements}")
    log(f"BLUE random placements:     {result.blue_random_placements}")


def write_csv(results: list[GameResult]):
    RESULTS_DIR.mkdir(exist_ok=True)

    with CSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "game_num",
                "seed",
                "winner_colour",
                "winner_label",
                "duration_seconds",
                "red_total_nodes",
                "blue_total_nodes",
                "red_turns_played",
                "blue_turns_played",
                "red_avg_nodes_per_turn",
                "blue_avg_nodes_per_turn",
                "red_random_placements",
                "blue_random_placements",
            ],
        )

        writer.writeheader()

        for r in results:
            writer.writerow({
                "game_num": r.game_num,
                "seed": r.seed,
                "winner_colour": r.winner_colour,
                "winner_label": r.winner_label,
                "duration_seconds": f"{r.duration_seconds:.3f}",
                "red_total_nodes": r.red_total_nodes,
                "blue_total_nodes": r.blue_total_nodes,
                "red_turns_played": r.red_turns_played,
                "blue_turns_played": r.blue_turns_played,
                "red_avg_nodes_per_turn": f"{r.red_avg_nodes_per_turn:.3f}",
                "blue_avg_nodes_per_turn": f"{r.blue_avg_nodes_per_turn:.3f}",
                "red_random_placements": r.red_random_placements,
                "blue_random_placements": r.blue_random_placements,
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

    log()
    log("=" * 70)
    log("CURRENT SUMMARY")
    log("=" * 70)
    log(f"Total games:              {total}")
    log(f"RED wins:                 {red_wins}")
    log(f"BLUE wins:                {blue_wins}")
    log(f"Draws:                    {draws}")
    log(f"Average duration:         {avg_duration:.2f}s")
    log(f"CSV saved to:             {CSV_PATH}")
    log(f"TXT saved to:             {TXT_PATH}")
    log("=" * 70)


async def run_benchmark(num_games: int = 20):
    results: list[GameResult] = []

    for game_num in range(1, num_games + 1):
        seed = 10_000 + game_num

        result = await play_one_game(game_num, seed)
        results.append(result)

        write_csv(results)
        log_summary(results)

    return results


async def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    TXT_PATH.write_text("NEGAMAX SELF-PLAY RANDOM-PLACEMENT REPORT\n")
    log("=" * 70)

    # Start with 20. If fast, increase to 50.
    results = await run_benchmark(num_games=20)

    log()
    log("FINAL RESULTS")
    log_summary(results)

    write_csv(results)


if __name__ == "__main__":
    asyncio.run(main())