import asyncio
import csv
import importlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

from referee.game import Player, PlayerColor, Action
from referee.game.board import Board
from referee.game.constants import BOARD_N
from referee.game.coord import CARDINAL_DIRECTIONS
from referee.run import run_game


# ============================================================
# CONFIG
# ============================================================

AGENT_MODULE = "agent_pvs_aspiration_timed_drawaware_tuned"

RESULTS_DIR = Path("ml_value_fitting_results_matched")
DATASET_CSV = RESULTS_DIR / "selfplay_value_dataset_matched.csv"
TRAINING_CSV = RESULTS_DIR / "training_log_matched.csv"
WEIGHTS_JSON = RESULTS_DIR / "learned_linear_weights_matched.json"
WEIGHTS_SNIPPET = RESULTS_DIR / "learned_weights_snippet_matched.py"
REPORT_TXT = RESULTS_DIR / "supervised_value_fitting_report_matched.txt"

NUM_SELFPLAY_GAMES = 5
USE_RANDOM_PLACEMENT_WRAPPER = True

STATE_SAMPLE_EVERY = 2
MAX_STATES_PER_GAME = 120

EPOCHS = 700
LEARNING_RATE = 0.04
L2_REGULARISATION = 0.001

WIN_TARGET = 1.0
# draw is mildly bad
DRAW_TARGET = -0.5
LOSS_TARGET = -1.0

TRAINING_OPPONENTS = [
    "greedy_eval_agent",
    "minimax_depth2_agent",
    "minimax_depth3_agent",
]

NUM_GAMES_PER_OPPONENT = 8
USE_OPPONENT_GAMES = True


# ============================================================
# CURRENT AGENT BASELINE WEIGHTS
# ============================================================

BASE_AGENT_WEIGHTS = {
    "mobility_weight": 0.7,
    "material_weight": 13.0,
    "position_weight": 1.8,
    "threat_weight": 7.8,
    "stack_count_weight": 2.0,
    "opp_elimination_weight": 15.0,
    "endgame_pursuit_weight": 6.0,
    "material_diff_weight": 2.0,
}


# ============================================================
# FEATURES MATCHING YOUR CURRENT _evaluate_bitboard()
# ============================================================

FEATURE_NAMES = [
    "mobility_raw",
    "material_raw",
    "position_raw",
    "threat_raw",
    "stack_count_raw",
    "opp_elimination_raw",
    "endgame_pursuit_raw",
    "material_diff_raw",
]

# These are only for normalising training inputs.
# The learned raw weights are converted back by dividing by these scales.
FEATURE_SCALES = {
    "mobility_raw": 40.0,
    "material_raw": 24.0,
    "position_raw": 8.0,
    "threat_raw": 8.0,
    "stack_count_raw": 8.0,
    "opp_elimination_raw": 1.0,
    "endgame_pursuit_raw": 80.0,
    "material_diff_raw": 24.0,
}


# ============================================================
# LOGGING
# ============================================================

def log(message: str = ""):
    RESULTS_DIR.mkdir(exist_ok=True)
    with REPORT_TXT.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def load_agent_class(module_name: str):
    module = importlib.import_module(module_name)
    return module.Agent


# ============================================================
# LEGAL ACTION COUNTING FOR MOBILITY
# ============================================================

def get_legal_actions_for_color(board: Board, color: PlayerColor) -> list[Action]:
    """
    Generates legal actions for a given colour.
    Used only for feature extraction.
    """
    from referee.game import Coord, PlaceAction, MoveAction, EatAction, CascadeAction

    actions = []

    if board.phase.value == 0:
        for r in range(BOARD_N):
            for c in range(BOARD_N):
                coord = Coord(r, c)
                if not board._cell_empty(coord):
                    continue

                if board.turn_count == 0 or not board._is_adjacent_to_opponent(coord):
                    actions.append(PlaceAction(coord))

        return actions

    for coord, cell in board._state.items():
        if cell.color != color:
            continue

        for direction in CARDINAL_DIRECTIONS:
            try:
                dest = coord + direction
            except ValueError:
                continue

            dest_cell = board._state[dest]

            if dest_cell.color == color.opponent and cell.height >= dest_cell.height:
                actions.append(EatAction(coord, direction))
            elif dest_cell.is_empty or dest_cell.color == color:
                actions.append(MoveAction(coord, direction))

        if cell.height >= 2:
            for direction in CARDINAL_DIRECTIONS:
                actions.append(CascadeAction(coord, direction))

    return actions


# ============================================================
# EXACT FEATURE EXTRACTION MATCHING CURRENT EVAL
# ============================================================

def extract_matched_eval_features(board: Board, perspective: PlayerColor) -> dict[str, float]:
    """
    Extract raw feature components matching your current _evaluate_bitboard().

    Your current eval is approximately:

        score =
            mobility_weight        * mobility_raw
          + material_weight        * material_raw
          + position_weight        * position_raw
          + threat_weight          * threat_raw
          + stack_count_weight     * stack_count_raw
          + opp_elimination_weight * opp_elimination_raw
          + endgame_pursuit_weight * endgame_pursuit_raw
          + material_diff_weight   * material_diff_raw
    """

    my_moves = len(get_legal_actions_for_color(board, perspective))

    my_material = 0
    opp_material = 0

    my_stacks = 0
    opp_stacks = 0

    my_coords = []
    opp_coords = []

    centre_diff = 0
    threat_raw = 0

    for coord, cell in board._state.items():
        if cell.is_empty:
            continue

        is_my_piece = cell.color == perspective
        multiplier = 1 if is_my_piece else -1

        # Matches:
        # score += multiplier * height * material_weight
        if is_my_piece:
            my_material += cell.height
            my_stacks += 1
            my_coords.append((coord.r, coord.c))
        else:
            opp_material += cell.height
            opp_stacks += 1
            opp_coords.append((coord.r, coord.c))

        # Matches:
        # if 2 <= r <= 5 and 2 <= c <= 5:
        #     score += multiplier * position_weight
        if 2 <= coord.r <= 5 and 2 <= coord.c <= 5:
            centre_diff += multiplier

        # Matches:
        # if height == 1:
        #     score -= multiplier * threat_weight
        #
        # Own singleton: multiplier = +1 -> -1 contribution.
        # Opp singleton: multiplier = -1 -> +1 contribution.
        if cell.height == 1:
            threat_raw -= multiplier

    material_diff = my_material - opp_material
    stack_diff = my_stacks - opp_stacks
    total_stacks = my_stacks + opp_stacks

    # Matches:
    # if opp_stacks > 0:
    #     score += opp_elimination_weight / opp_stacks
    if opp_stacks > 0:
        opp_elimination_raw = 1.0 / opp_stacks
    else:
        opp_elimination_raw = 0.0

    # Matches current endgame pursuit calculation exactly in raw form:
    #
    # if total_stacks <= 8 and material_diff > 0 and my_coords and opp_coords:
    #     min_dist = ...
    #     score += max(0, 8 - min_dist) * endgame_pursuit_weight * 5
    #     if opp_stacks <= 2:
    #         score += (3 - opp_stacks) * endgame_pursuit_weight * 5
    #         score += max(0, 8 - min_dist) * endgame_pursuit_weight * 2
    endgame_pursuit_raw = 0.0

    if total_stacks <= 8 and material_diff > 0 and my_coords and opp_coords:
        min_dist = min(
            abs(mr - or_) + abs(mc - oc)
            for mr, mc in my_coords
            for or_, oc in opp_coords
        )

        closeness = max(0, 8 - min_dist)

        endgame_pursuit_raw += closeness * 5.0

        if opp_stacks <= 2:
            endgame_pursuit_raw += (3 - opp_stacks) * 5.0
            endgame_pursuit_raw += closeness * 2.0

    # Matches:
    # if material_diff > 0:
    #     score += material_diff * material_diff_weight
    material_diff_raw = max(0.0, float(material_diff))

    return {
        "mobility_raw": float(my_moves),
        "material_raw": float(material_diff),
        "position_raw": float(centre_diff),
        "threat_raw": float(threat_raw),
        "stack_count_raw": float(stack_diff),
        "opp_elimination_raw": float(opp_elimination_raw),
        "endgame_pursuit_raw": float(endgame_pursuit_raw),
        "material_diff_raw": float(material_diff_raw),
    }


def evaluate_with_weights(features: dict[str, float], weights: dict[str, float]) -> float:
    """
    Sanity helper: this computes the same linear form as your agent eval.
    """

    return (
        features["mobility_raw"] * weights["mobility_weight"]
        + features["material_raw"] * weights["material_weight"]
        + features["position_raw"] * weights["position_weight"]
        + features["threat_raw"] * weights["threat_weight"]
        + features["stack_count_raw"] * weights["stack_count_weight"]
        + features["opp_elimination_raw"] * weights["opp_elimination_weight"]
        + features["endgame_pursuit_raw"] * weights["endgame_pursuit_weight"]
        + features["material_diff_raw"] * weights["material_diff_weight"]
    )


# ============================================================
# SELF-PLAY RECORDING
# ============================================================

@dataclass
class StoredState:
    game_id: int
    ply: int
    perspective: str
    features: dict[str, float]


class RecordingPlayer(Player):
    def __init__(
        self,
        color: PlayerColor,
        agent_cls,
        label: str,
        recorder: list[StoredState],
        game_id: int,
        random_placement: bool,
        seed: int,
    ):
        super().__init__(color)
        self.agent = agent_cls(color)
        self.label = label
        self.recorder = recorder
        self.game_id = game_id
        self.random_placement = random_placement
        self.rng = random.Random(seed)

        self.ply_counter = 0
        self.stored_this_game = 0

    async def action(self) -> Action:
        # Store play-phase states only.
        if (
            self.agent.board.phase.value != 0
            and self.ply_counter % STATE_SAMPLE_EVERY == 0
            and self.stored_this_game < MAX_STATES_PER_GAME
        ):
            features = extract_matched_eval_features(self.agent.board, self.color)

            self.recorder.append(
                StoredState(
                    game_id=self.game_id,
                    ply=self.ply_counter,
                    perspective=self.color.name,
                    features=features,
                )
            )

            self.stored_this_game += 1

        self.ply_counter += 1

        # Random placement wrapper for dataset diversity.
        if self.random_placement and self.agent.board.phase.value == 0:
            if hasattr(self.agent, "_get_placement_moves"):
                moves = self.agent._get_placement_moves()
                if moves:
                    return self.rng.choice(moves)

        # Use a simple full-time value; this is data generation, not final benchmarking.
        return self.agent.action(time_remaining=180.0)

    async def update(self, color: PlayerColor, action: Action):
        self.agent.update(color, action)

    def __str__(self):
        return self.label

class RecordingCandidatePlayer(Player):
    def __init__(
        self,
        color: PlayerColor,
        agent_cls,
        label: str,
        recorder: list[StoredState],
        game_id: int,
        random_placement: bool,
        seed: int,
    ):
        super().__init__(color)
        self.agent = agent_cls(color)
        self.label = label
        self.recorder = recorder
        self.game_id = game_id
        self.random_placement = random_placement
        self.rng = random.Random(seed)

        self.ply_counter = 0
        self.stored_this_game = 0

    async def action(self) -> Action:
        if (
            self.agent.board.phase.value != 0
            and self.ply_counter % STATE_SAMPLE_EVERY == 0
            and self.stored_this_game < MAX_STATES_PER_GAME
        ):
            features = extract_matched_eval_features(self.agent.board, self.color)

            self.recorder.append(
                StoredState(
                    game_id=self.game_id,
                    ply=self.ply_counter,
                    perspective=self.color.name,
                    features=features,
                )
            )

            self.stored_this_game += 1

        self.ply_counter += 1

        if self.random_placement and self.agent.board.phase.value == 0:
            if hasattr(self.agent, "_get_placement_moves"):
                moves = self.agent._get_placement_moves()
                if moves:
                    return self.rng.choice(moves)

        return self.agent.action(time_remaining=180.0)

    async def update(self, color: PlayerColor, action: Action):
        self.agent.update(color, action)

    def __str__(self):
        return self.label


class PlainOpponentPlayer(Player):
    def __init__(self, color: PlayerColor, agent_cls, label: str):
        super().__init__(color)
        self.agent = agent_cls(color)
        self.label = label

    async def action(self) -> Action:
        return self.agent.action(time_remaining=180.0)

    async def update(self, color: PlayerColor, action: Action):
        self.agent.update(color, action)

    def __str__(self):
        return self.label

async def run_candidate_vs_opponent_game(
    game_id: int,
    seed: int,
    opponent_module: str,
    candidate_as_red: bool,
) -> tuple[list[StoredState], str]:
    candidate_cls = load_agent_class(AGENT_MODULE)
    opponent_cls = load_agent_class(opponent_module)

    stored_states: list[StoredState] = []

    if candidate_as_red:
        red = RecordingCandidatePlayer(
            PlayerColor.RED,
            candidate_cls,
            label="CANDIDATE_RED",
            recorder=stored_states,
            game_id=game_id,
            random_placement=USE_RANDOM_PLACEMENT_WRAPPER,
            seed=seed + 1,
        )

        blue = PlainOpponentPlayer(
            PlayerColor.BLUE,
            opponent_cls,
            label="OPPONENT_BLUE",
        )

    else:
        red = PlainOpponentPlayer(
            PlayerColor.RED,
            opponent_cls,
            label="OPPONENT_RED",
        )

        blue = RecordingCandidatePlayer(
            PlayerColor.BLUE,
            candidate_cls,
            label="CANDIDATE_BLUE",
            recorder=stored_states,
            game_id=game_id,
            random_placement=USE_RANDOM_PLACEMENT_WRAPPER,
            seed=seed + 2,
        )

    winner = await run_game(players=[red, blue], event_handlers=[])

    if winner is None:
        winner_label = "DRAW"
    else:
        winner_label = winner.label

    return stored_states, winner_label

async def run_selfplay_game(game_id: int, seed: int) -> tuple[list[StoredState], str]:
    agent_cls = load_agent_class(AGENT_MODULE)

    stored_states: list[StoredState] = []

    red = RecordingPlayer(
        PlayerColor.RED,
        agent_cls,
        label="RED_AGENT",
        recorder=stored_states,
        game_id=game_id,
        random_placement=USE_RANDOM_PLACEMENT_WRAPPER,
        seed=seed + 1,
    )

    blue = RecordingPlayer(
        PlayerColor.BLUE,
        agent_cls,
        label="BLUE_AGENT",
        recorder=stored_states,
        game_id=game_id,
        random_placement=USE_RANDOM_PLACEMENT_WRAPPER,
        seed=seed + 2,
    )

    winner = await run_game(players=[red, blue], event_handlers=[])

    if winner is None:
        winner_label = "DRAW"
    else:
        winner_label = winner.label

    return stored_states, winner_label


# ============================================================
# DATASET
# ============================================================

def target_for_state(state: StoredState, winner_label: str) -> float:
    """
    Label a stored board state from that state's player's perspective.

    Since the assignment rewards wins, draws are treated as mildly bad,
    not neutral.
    """
    if winner_label == "DRAW":
        return DRAW_TARGET

    if state.perspective == "RED" and winner_label in ("RED_AGENT", "CANDIDATE_RED"):
        return WIN_TARGET

    if state.perspective == "BLUE" and winner_label in ("BLUE_AGENT", "CANDIDATE_BLUE"):
        return WIN_TARGET

    return LOSS_TARGET


def save_dataset(rows: list[dict]):
    RESULTS_DIR.mkdir(exist_ok=True)

    fieldnames = [
        "game_id",
        "ply",
        "perspective",
        "winner",
        "target",
        "baseline_eval_score",
        *FEATURE_NAMES,
    ]

    with DATASET_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# TRAINING
# ============================================================

def normalise_feature_vector(row: dict) -> list[float]:
    """
    Returns scaled features for gradient descent.
    """

    return [
        float(row[name]) / FEATURE_SCALES[name]
        for name in FEATURE_NAMES
    ]


def dot(w: list[float], x: list[float]) -> float:
    return sum(wi * xi for wi, xi in zip(w, x))


def train_linear_model(dataset: list[dict]) -> list[float]:
    """
    Batch gradient descent for linear regression.

    Model:
        pred = sum(w_i * normalised_feature_i)

    Target:
        +1 win, 0 draw, -1 loss from that state's perspective.
    """

    xs = [normalise_feature_vector(row) for row in dataset]
    ys = [float(row["target"]) for row in dataset]

    rng = random.Random(123)
    w = [rng.uniform(-0.05, 0.05) for _ in FEATURE_NAMES]

    with TRAINING_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "loss"])
        writer.writeheader()

        n = len(xs)

        for epoch in range(1, EPOCHS + 1):
            grads = [0.0 for _ in w]
            loss = 0.0

            for x, y in zip(xs, ys):
                pred = dot(w, x)
                err = pred - y
                loss += err * err

                for i in range(len(w)):
                    grads[i] += 2.0 * err * x[i]

            # L2 regularisation
            for i in range(len(w)):
                loss += L2_REGULARISATION * w[i] * w[i]
                grads[i] += 2.0 * L2_REGULARISATION * w[i]

            loss /= n

            for i in range(len(w)):
                w[i] -= LEARNING_RATE * grads[i] / n

            if epoch == 1 or epoch % 25 == 0:
                writer.writerow({"epoch": epoch, "loss": f"{loss:.8f}"})

    return w


def convert_normalised_weights_to_agent_weights(w_scaled: list[float]) -> dict[str, float]:
    """
    Converts weights learned on normalised features back to raw-feature weights.

    Since:
        pred = w_scaled_i * (raw_i / scale_i)

    equivalent raw coefficient is:
        raw_weight_i = w_scaled_i / scale_i

    Then we map these raw coefficients to your agent's weight names.

    Because outcome targets are only in [-1, 1], raw coefficients are small.
    We rescale them to stay near your current hand-tuned magnitude.
    """

    raw_coeffs = {
        name: w_scaled[i] / FEATURE_SCALES[name]
        for i, name in enumerate(FEATURE_NAMES)
    }

    # Start from your current weights and adjust them according to the learned signs/magnitudes.
    #
    # Important:
    # We keep weights in sensible ranges because this supervised learner is noisy.
    # The learned weights should be treated as candidate tuning suggestions, not blindly trusted.
    learned_strength = {
        name: raw_coeffs[name]
        for name in FEATURE_NAMES
    }

    # Positive features should generally have positive weights in your evaluation.
    # If gradient descent learns a negative sign for one, we do not immediately flip your agent;
    # instead, we shrink that feature slightly.
    def adjust(base, raw_value, scale=1.0, lo=0.1, hi=30.0):
        if raw_value >= 0:
            factor = 1.0 + min(0.35, abs(raw_value) * scale)
        else:
            factor = 1.0 - min(0.30, abs(raw_value) * scale)

        return max(lo, min(hi, base * factor))

    converted = {
        "mobility_weight": adjust(
            BASE_AGENT_WEIGHTS["mobility_weight"],
            learned_strength["mobility_raw"],
            scale=25.0,
            lo=0.2,
            hi=1.5,
        ),
        "material_weight": adjust(
            BASE_AGENT_WEIGHTS["material_weight"],
            learned_strength["material_raw"],
            scale=80.0,
            lo=8.0,
            hi=18.0,
        ),
        "position_weight": adjust(
            BASE_AGENT_WEIGHTS["position_weight"],
            learned_strength["position_raw"],
            scale=25.0,
            lo=0.4,
            hi=4.0,
        ),
        "threat_weight": adjust(
            BASE_AGENT_WEIGHTS["threat_weight"],
            learned_strength["threat_raw"],
            scale=25.0,
            lo=2.0,
            hi=12.0,
        ),
        "stack_count_weight": adjust(
            BASE_AGENT_WEIGHTS["stack_count_weight"],
            learned_strength["stack_count_raw"],
            scale=35.0,
            lo=0.3,
            hi=5.0,
        ),
        "opp_elimination_weight": adjust(
            BASE_AGENT_WEIGHTS["opp_elimination_weight"],
            learned_strength["opp_elimination_raw"],
            scale=8.0,
            lo=2.0,
            hi=30.0,
        ),
        "endgame_pursuit_weight": adjust(
            BASE_AGENT_WEIGHTS["endgame_pursuit_weight"],
            learned_strength["endgame_pursuit_raw"],
            scale=60.0,
            lo=1.0,
            hi=12.0,
        ),
        "material_diff_weight": adjust(
            BASE_AGENT_WEIGHTS["material_diff_weight"],
            learned_strength["material_diff_raw"],
            scale=60.0,
            lo=0.3,
            hi=6.0,
        ),
    }

    return converted


def save_weights(w_scaled: list[float], converted: dict[str, float]):
    raw_coeffs = {
        name: w_scaled[i] / FEATURE_SCALES[name]
        for i, name in enumerate(FEATURE_NAMES)
    }

    output = {
        "feature_names": FEATURE_NAMES,
        "feature_scales": FEATURE_SCALES,
        "scaled_linear_weights": dict(zip(FEATURE_NAMES, w_scaled)),
        "raw_feature_coefficients": raw_coeffs,
        "base_agent_weights": BASE_AGENT_WEIGHTS,
        "converted_agent_weights": converted,
    }

    WEIGHTS_JSON.write_text(json.dumps(output, indent=2), encoding="utf-8")

    snippet = "OPTIMAL_WEIGHTS = " + json.dumps(converted, indent=4) + "\n"
    WEIGHTS_SNIPPET.write_text(snippet, encoding="utf-8")


# ============================================================
# MAIN
# ============================================================

async def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    REPORT_TXT.write_text(
        "SUPERVISED VALUE FITTING FROM SELF-PLAY STATES\n",
        encoding="utf-8",
    )

    log(f"Agent module: {AGENT_MODULE}")
    log(f"Self-play games: {NUM_SELFPLAY_GAMES}")
    log(f"Random placement wrapper: {USE_RANDOM_PLACEMENT_WRAPPER}")
    log(f"State sample every: {STATE_SAMPLE_EVERY}")
    log(f"Max states per game: {MAX_STATES_PER_GAME}")
    log("Features match current _evaluate_bitboard() weighted terms.")
    log("=" * 80)

    dataset_rows = []

    start = time.time()

    # ========================================================
    # 1. SELF-PLAY DATA COLLECTION
    # ========================================================

    for game_id in range(1, NUM_SELFPLAY_GAMES + 1):
        seed = 1_000_000 + game_id

        try:
            states, winner = await run_selfplay_game(game_id, seed)
        except Exception as e:
            log(f"Game {game_id} ERROR: {repr(e)}")
            continue

        log(f"Game {game_id:03d}: winner={winner}, stored_states={len(states)}")

        for state in states:
            target = target_for_state(state, winner)
            baseline_eval = evaluate_with_weights(state.features, BASE_AGENT_WEIGHTS)

            row = {
                "game_id": state.game_id,
                "ply": state.ply,
                "perspective": state.perspective,
                "winner": winner,
                "target": target,
                "baseline_eval_score": baseline_eval,
            }

            for name in FEATURE_NAMES:
                row[name] = state.features[name]

            dataset_rows.append(row)

        save_dataset(dataset_rows)

    # ========================================================
    # 2. CANDIDATE VS BENCHMARK OPPONENT DATA COLLECTION
    # ========================================================
    # Put the opponent-game block here, after self-play collection
    # and before the empty-dataset check/training step.

    if USE_OPPONENT_GAMES:
        log("=" * 80)
        log("Collecting candidate-vs-opponent training games...")
        log(f"Opponents: {TRAINING_OPPONENTS}")
        log("=" * 80)

        opponent_game_id = NUM_SELFPLAY_GAMES + 1

        for opponent in TRAINING_OPPONENTS:
            for game_num in range(1, NUM_GAMES_PER_OPPONENT + 1):
                for candidate_as_red in (True, False):
                    seed = (
                        2_000_000
                        + opponent_game_id * 100
                        + TRAINING_OPPONENTS.index(opponent) * 10
                        + (0 if candidate_as_red else 1)
                    )

                    try:
                        states, winner = await run_candidate_vs_opponent_game(
                            game_id=opponent_game_id,
                            seed=seed,
                            opponent_module=opponent,
                            candidate_as_red=candidate_as_red,
                        )
                    except Exception as e:
                        log(
                            f"Opponent game {opponent_game_id} "
                            f"vs {opponent} ERROR: {repr(e)}"
                        )
                        opponent_game_id += 1
                        continue

                    colour = "RED" if candidate_as_red else "BLUE"

                    log(
                        f"Opponent game {opponent_game_id:03d}: "
                        f"candidate={colour}, opponent={opponent}, "
                        f"winner={winner}, stored_states={len(states)}"
                    )

                    for state in states:
                        target = target_for_state(state, winner)
                        baseline_eval = evaluate_with_weights(
                            state.features,
                            BASE_AGENT_WEIGHTS,
                        )

                        row = {
                            "game_id": state.game_id,
                            "ply": state.ply,
                            "perspective": state.perspective,
                            "winner": winner,
                            "target": target,
                            "baseline_eval_score": baseline_eval,
                        }

                        for name in FEATURE_NAMES:
                            row[name] = state.features[name]

                        dataset_rows.append(row)

                    save_dataset(dataset_rows)
                    opponent_game_id += 1

    # ========================================================
    # 3. TRAINING
    # ========================================================

    if not dataset_rows:
        raise RuntimeError("No dataset rows collected. Check self-play/game runner.")

    log("=" * 80)
    log(f"Collected dataset rows: {len(dataset_rows)}")
    log("Training matched linear value model...")

    w_scaled = train_linear_model(dataset_rows)
    converted = convert_normalised_weights_to_agent_weights(w_scaled)

    save_weights(w_scaled, converted)

    log("Training complete.")
    log("")
    log("Scaled learned feature weights:")
    for name, value in zip(FEATURE_NAMES, w_scaled):
        log(f"  {name:<28} {value:.8f}")

    log("")
    log("Converted candidate agent weights:")
    for key, value in converted.items():
        log(f"  {key:<28} {value:.6f}")

    log("")
    log(f"Dataset CSV: {DATASET_CSV}")
    log(f"Training CSV: {TRAINING_CSV}")
    log(f"Weights JSON: {WEIGHTS_JSON}")
    log(f"Weights snippet: {WEIGHTS_SNIPPET}")
    log(f"Elapsed: {time.time() - start:.1f}s")

    print("\nConverted candidate weights:")
    print(json.dumps(converted, indent=2))
    print(f"\nSaved to: {WEIGHTS_SNIPPET}")
    print("IMPORTANT: benchmark these before using them in your final agent.")

if __name__ == "__main__":
    asyncio.run(main())