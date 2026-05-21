import asyncio
from dataclasses import dataclass

from referee_modified.game import Player, PlayerColor, Action
from referee_modified.run import run_game

from negamax_agent import Agent


class TestPlayer(Player):
    def __init__(
        self,
        color: PlayerColor,
        use_pvs: bool,
        use_aspiration: bool,
        label: str
    ):
        super().__init__(color)
        self.agent = Agent(
            color,
            use_pvs=use_pvs,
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
    red_use_pvs: bool,
    blue_use_pvs: bool,
    use_aspiration: bool
) -> GameResult:
    red_label = "PVS" if red_use_pvs else "NEGAMAX"
    blue_label = "PVS" if blue_use_pvs else "NEGAMAX"

    red_player = TestPlayer(
        PlayerColor.RED,
        use_pvs=red_use_pvs,
        use_aspiration=use_aspiration,
        label=red_label
    )

    blue_player = TestPlayer(
        PlayerColor.BLUE,
        use_pvs=blue_use_pvs,
        use_aspiration=use_aspiration,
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
        scores["PVS"] += 0.5
        scores["NEGAMAX"] += 0.5
        scores["DRAW"] += 1
    else:
        scores[result.winner_label] += 1.0


def print_result(result: GameResult, scores):
    print(
        f"RED={result.red_label}, BLUE={result.blue_label}, "
        f"winner={result.winner_label}"
    )
    print(
        f"Current score -> PVS: {scores['PVS']}, "
        f"NEGAMAX: {scores['NEGAMAX']}, draws: {scores['DRAW']}"
    )


async def run_comparison(num_pairs: int = 5, use_aspiration: bool = False):
    """
    Each pair has:
    1. PVS as RED vs NEGAMAX as BLUE
    2. NEGAMAX as RED vs PVS as BLUE

    This controls for Red/first-player advantage.

    use_aspiration=False:
        compares full-window PVS vs full-window Negamax.

    use_aspiration=True:
        compares aspiration-window PVS vs aspiration-window Negamax.
        This only works fairly if _aspiration_search() also respects self.use_pvs.
    """

    mode = "WITH aspiration windows" if use_aspiration else "WITHOUT aspiration windows"

    print("\n===================================")
    print(f"Comparing PVS vs NEGAMAX {mode}")
    print("===================================")

    scores = {
        "PVS": 0.0,
        "NEGAMAX": 0.0,
        "DRAW": 0
    }

    results = []

    for i in range(num_pairs):
        print(f"\nPair {i + 1}/{num_pairs}")

        # Game 1: PVS as Red
        result = await play_one_game(
            red_use_pvs=True,
            blue_use_pvs=False,
            use_aspiration=use_aspiration
        )
        results.append(result)
        update_scores(scores, result)
        print_result(result, scores)

        # Game 2: Negamax as Red
        result = await play_one_game(
            red_use_pvs=False,
            blue_use_pvs=True,
            use_aspiration=use_aspiration
        )
        results.append(result)
        update_scores(scores, result)
        print_result(result, scores)

    print("\n========== FINAL RESULTS ==========")
    print(f"Mode:          {mode}")
    print(f"PVS score:     {scores['PVS']}")
    print(f"NEGAMAX score: {scores['NEGAMAX']}")
    print(f"Draws:         {scores['DRAW']}")
    print("===================================")

    return results, scores


async def main():
    # Test 1: fair pure comparison, no aspiration windows
    await run_comparison(num_pairs=5, use_aspiration=False)

    # Test 2: comparison with aspiration windows enabled
    # Only meaningful if _aspiration_search() uses self.use_pvs.
    await run_comparison(num_pairs=5, use_aspiration=True)


if __name__ == "__main__":
    asyncio.run(main())