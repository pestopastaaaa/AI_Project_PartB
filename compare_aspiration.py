import asyncio
from dataclasses import dataclass

from referee_modified.game import Player, PlayerColor, Action
from referee_modified.run import run_game

from negamax_agent import Agent


class TestPlayer(Player):
    def __init__(
        self, 
        color: PlayerColor, 
        use_aspiration: bool, 
        label: str
    ):
        super().__init__(color)
        self.agent = Agent(
            color, 
            use_aspiration=use_aspiration
        )
        self.label = label

    async def action(self) -> Action:
        return self.agent.action()

    async def update(self, color: PlayerColor, action: Action):
        self.agent.update(color, action)

    def __str__(self):
        return f"{self.label}-{self.color}"


@dataclass
class GameResult:
    red_label: str
    blue_label: str
    winner_label: str


async def play_one_game(
        red_use_aspiration: bool, 
        blue_use_aspiration: bool
) -> GameResult:
    red_label = "ASP" if red_use_aspiration else "FULL"
    blue_label = "ASP" if blue_use_aspiration else "FULL"

    red_player = TestPlayer(
        PlayerColor.RED,
        use_aspiration=red_use_aspiration,
        label=red_label
    )

    blue_player = TestPlayer(
        PlayerColor.BLUE,
        use_aspiration=blue_use_aspiration,
        label=blue_label
    )

    winner = await run_game(
        players=[red_player, blue_player],
        event_handlers=[]
    )

    if winner is None:
        winner_label = "DRAW"
    else:
        winner_label = winner.label

    return GameResult(
        red_label=red_label,
        blue_label=blue_label,
        winner_label=winner_label
    )

def update_scores(scores, result: GameResult):
    if result.winner_label == "DRAW":
        scores["ASP"] += 0.5
        scores["FULL"] += 0.5
        scores["DRAW"] += 1
    else:
        scores[result.winner_label] += 1.0


def print_result(result: GameResult, scores):
    print(
        f"RED={result.red_label}, BLUE={result.blue_label}, "
        f"winner={result.winner_label}"
    )
    print(
        f"Current score -> ASP: {scores['ASP']}, "
        f"FULL: {scores['FULL']}, draws: {scores['DRAW']}"
    )

async def run_comparison(num_pairs: int = 5):
    """
    Each pair has:
    1. ASP as RED vs FULL as BLUE
    2. FULL as RED vs ASP as BLUE

    This controls for Red/first-player advantage.
    """

    scores = {
        "ASP": 0.0,
        "FULL": 0.0,
        "DRAW": 0
    }

    results = []

    for i in range(num_pairs):
        print(f"\nPair {i + 1}/{num_pairs}")

        # Game 1: Aspiration as Red
        result = await play_one_game(
            red_use_aspiration=True,
            blue_use_aspiration=False
        )
        results.append(result)
        update_scores(scores, result)
        print_result(result, scores)

        # Game 2: Full-window as Red
        result = await play_one_game(
            red_use_aspiration=False,
            blue_use_aspiration=True
        )
        results.append(result)
        update_scores(scores, result)
        print_result(result, scores)

    print("\n========== FINAL RESULTS ==========")
    print(f"ASP score:  {scores['ASP']}")
    print(f"FULL score: {scores['FULL']}")
    print(f"Draws:      {scores['DRAW']}")
    print("===================================")

    return results, scores

if __name__ == "__main__":
    asyncio.run(run_comparison(num_pairs=5))