# ruff: noqa: E402
from dotenv import load_dotenv

load_dotenv(dotenv_path=".env", override=False)

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from types import FrameType
from typing import Optional
from urllib.parse import urlparse

import requests
from arc_agi.scorecard import EnvironmentScorecard  # type: ignore[import-untyped]

from benchmarking import BenchmarkingAgent, Swarm
from benchmarking.base import ExitReason
from benchmarking.cli_list import print_requested_resource_lists
from benchmarking.model_config import (
    get_model_config,
)
from benchmarking.model_config import (
    list_model_config_ids as _list_model_config_ids,
)
from benchmarking.rehydration import (
    PreparedRehydration,
    RehydrationError,
    parse_rehydrate_args,
    prepare_rehydration,
)
from benchmarking.runtime_clients import validate_model_credentials
from benchmarking.swarm import SwarmPreflightError, log_swarm_failure

logger = logging.getLogger()


def list_model_config_ids() -> list[str]:
    """Retain the CLI module's public config-listing helper."""

    return _list_model_config_ids()

DEFAULT_ARC_BASE_URL = "https://arcprize.org"
SCHEME = os.environ.get("SCHEME", "http")
HOST = os.environ.get("HOST", "localhost")
PORT = os.environ.get("PORT", 8001)
ARC_BASE_URL = os.environ.get("ARC_BASE_URL")


def build_root_url() -> str:
    """Prefer ARC_BASE_URL, otherwise use explicit local host settings, else hosted ARC."""
    if ARC_BASE_URL:
        parsed = urlparse(ARC_BASE_URL)
        if parsed.scheme and parsed.netloc:
            return ARC_BASE_URL.rstrip("/")

    # Only use localhost-style settings if the user explicitly configured them.
    if any(key in os.environ for key in ("SCHEME", "HOST", "PORT")):
        # Hide standard ports in URL
        if (SCHEME == "http" and str(PORT) == "80") or (
            SCHEME == "https" and str(PORT) == "443"
        ):
            return f"{SCHEME}://{HOST}"
        return f"{SCHEME}://{HOST}:{PORT}"

    return DEFAULT_ARC_BASE_URL


ROOT_URL = build_root_url()


def build_headers() -> dict[str, str]:
    return {
        "X-API-Key": os.getenv("ARC_API_KEY", ""),
        "Accept": "application/json",
    }


def fetch_available_games(root_url: str) -> list[str]:
    games: list[str] = []
    try:
        with requests.Session() as session:
            session.headers.update(build_headers())
            response = session.get(f"{root_url}/api/games", timeout=10)

        if response.status_code != 200:
            logger.error(
                "API request failed with status %s: %s",
                response.status_code,
                response.text[:200],
            )
            return []

        try:
            payload = response.json()
        except ValueError as e:
            logger.error("Failed to parse games response: %s", e)
            logger.error("Response content: %s", response.text[:200])
            return []

        for game in payload:
            if isinstance(game, dict) and "game_id" in game:
                games.append(str(game["game_id"]))
        return games
    except requests.exceptions.RequestException as e:
        logger.error("Failed to connect to API server: %s", e)
        return []


def validate_required_model_credentials(config_id: Optional[str]) -> None:
    selected_config_id = config_id or BenchmarkingAgent.MODEL_CONFIG_ID
    entry = get_model_config(selected_config_id)

    client_cfg = entry.get("client", {})
    if not isinstance(client_cfg, dict):
        raise ValueError(
            f"Model config '{selected_config_id}' is missing client configuration."
        )

    validate_model_credentials(
        runtime_config=entry.get("runtime", {}),
        client_config=client_cfg,
        config_id=selected_config_id,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ARC-AGI-3 Benchmarking")
    parser.add_argument(
        "-g",
        "--game",
        help="Choose a specific game_id for the agent to play. If none specified, an agent swarm will play all available games.",
    )
    parser.add_argument(
        "-t",
        "--tags",
        type=str,
        help="Comma-separated list of tags for the scorecard (e.g., 'experiment,v1.0')",
        default=None,
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        help="Model config ID to use (from model_configs.yaml)",
        default=None,
    )
    parser.add_argument(
        "--list-games",
        action="store_true",
        help="List available game IDs and exit.",
    )
    parser.add_argument(
        "--list-configs",
        action="store_true",
        help="List available model config IDs and exit.",
    )
    parser.add_argument(
        "--rehydrate",
        action="append",
        metavar="KEY=PATH",
        help=(
            "Resume a previous session. Repeat for each input: "
            "recording=<toolkit .jsonl> and state=<state_step_NNNN.json>. "
            "Requires --config and a single -g game."
        ),
    )
    return parser


# Process exit code when rehydration fails (offline validation or replay)
# (2 is taken by argparse usage errors).
REHYDRATION_EXIT_CODE = 3


def resolve_rehydration(
    args: argparse.Namespace, games: list[str]
) -> Optional[PreparedRehydration]:
    """Validate rehydration inputs offline, before any scorecard is opened."""
    if not args.rehydrate:
        return None
    if not args.config:
        raise RehydrationError("--rehydrate requires --config.")
    prepared = prepare_rehydration(
        parse_rehydrate_args(args.rehydrate),
        config_id=args.config,
        game_ids=games,
    )
    logger.info(
        f"Rehydrating {prepared.snapshot.source.game_id} at step "
        f"{prepared.snapshot.step} from run {prepared.snapshot.source.run_id}."
    )
    return prepared


_shutting_down = False
_swarm: Optional[Swarm] = None
SHUTDOWN_BUDGET_SECONDS = 45.0


def finish_swarm(swarm: Swarm) -> EnvironmentScorecard | None:
    """Attempt agent cleanup even when closing remote state fails."""
    scorecard = None
    try:
        scorecard = swarm.close_scorecard()
    except Exception as error:
        log_swarm_failure("Scorecard close", error)
    try:
        swarm.cleanup(scorecard)
    except Exception as error:
        log_swarm_failure("Agent cleanup", error)
    return scorecard


def finish_swarm_for_shutdown(swarm: Swarm) -> EnvironmentScorecard | None:
    """Reserve local cleanup time even when the remote close or its lock stalls."""
    deadline = time.monotonic() + SHUTDOWN_BUDGET_SECONDS
    closed: list[EnvironmentScorecard | None] = []

    def close_remote() -> None:
        try:
            closed.append(swarm.close_scorecard())
        except Exception as error:
            log_swarm_failure("Scorecard close", error)

    closing = threading.Thread(target=close_remote, name="shutdown-close", daemon=True)
    closing.start()
    # Allow an in-flight Toolkit open (HTTP timeout=10) and the close request,
    # while reserving five seconds of the default budget for local writes.
    local_reserve = min(5.0, SHUTDOWN_BUDGET_SECONDS * 0.25)
    closing.join(timeout=max(0.0, SHUTDOWN_BUDGET_SECONDS - local_reserve))
    close_pending = closing.is_alive()
    scorecard = closed[0] if not close_pending and closed else None
    if close_pending:
        logger.warning("Scorecard close deadline exceeded; attempting local cleanup.")

    def cleanup_local() -> None:
        try:
            swarm.cleanup(scorecard)
        except Exception as error:
            log_swarm_failure("Agent cleanup", error)
        if close_pending:
            closing.join(timeout=max(0.0, deadline - time.monotonic()))
            if not closing.is_alive():
                late_scorecard = closed[0] if closed else None
                try:
                    swarm.cleanup(late_scorecard)
                except Exception as error:
                    log_swarm_failure("Late scorecard cleanup", error)

    cleanup = threading.Thread(
        target=cleanup_local, name="shutdown-cleanup", daemon=True
    )
    cleanup.start()
    cleanup.join(timeout=max(0.0, deadline - time.monotonic()))
    if cleanup.is_alive():
        logger.warning(
            "Shutdown recovery exceeded %.1f seconds; exiting.",
            SHUTDOWN_BUDGET_SECONDS,
        )
    return closed[0] if not closing.is_alive() and closed else scorecard


def handle_shutdown_signal(signum: int, frame: Optional[FrameType]) -> None:
    """Close the scorecard and exit 128 + signum (130 for SIGINT, 143 for SIGTERM)."""
    # A second signal runs nested on this same thread, so guard with a flag, not a lock.
    global _shutting_down
    name = signal.Signals(signum).name
    if _shutting_down:
        logger.info(f"Ignoring {name}: shutdown already in progress.")
        return
    _shutting_down = True
    logger.info(f"Received {name}, shutting down.")

    if _swarm is None:
        logger.info("SHUTDOWN: no scorecard opened")
    else:
        _swarm.request_shutdown()
        scorecard = finish_swarm_for_shutdown(_swarm)
        if scorecard:
            logger.info("--- EXISTING SCORECARD REPORT ---")
            logger.info(json.dumps(scorecard.model_dump(), indent=2))

        # Provide web link to scorecard
        if _swarm.card_id:
            scorecard_url = f"{ROOT_URL}/scorecards/{_swarm.card_id}"
            logger.info(f"View your scorecard online: {scorecard_url}")

    sys.exit(128 + signum)


def main() -> None:
    global _swarm

    log_level = logging.INFO
    if os.environ.get("DEBUG", "False") == "True":
        log_level = logging.DEBUG

    logger.setLevel(log_level)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setLevel(log_level)
    stdout_handler.setFormatter(formatter)

    file_handler = logging.FileHandler("logs.log", mode="w")
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stdout_handler)

    # Avoid importing Gemini transport dependencies for other providers.
    if google_http := sys.modules.get("benchmarking.google_http"):
        google_http.reset_diagnostics()

    # Before any startup work; this also replaces an inherited SIG_IGN.
    signal.signal(signal.SIGINT, handle_shutdown_signal)
    signal.signal(signal.SIGTERM, handle_shutdown_signal)

    # logging.getLogger("requests").setLevel(logging.CRITICAL)
    # logging.getLogger("werkzeug").setLevel(logging.CRITICAL)

    parser = build_parser()
    args = parser.parse_args()

    if print_requested_resource_lists(
        args,
        root_url=ROOT_URL,
        fetch_available_games=fetch_available_games,
    ):
        return

    try:
        validate_required_model_credentials(args.config)
    except ValueError as e:
        logger.error(str(e))
        raise SystemExit(2) from e

    print(f"{ROOT_URL}/api/games")

    # Get the list of games from the API
    full_games = fetch_available_games(ROOT_URL)

    games = full_games[:]
    if args.game:
        filters = args.game.split(",")
        games = [
            gid
            for gid in full_games
            if any(gid.startswith(prefix) for prefix in filters)
        ]

    logger.info(f"Game list: {games}")

    if not games:
        if full_games:
            logger.error(
                f"The specified game '{args.game}' does not exist or is not available with your API key. Please try a different game."
            )
        else:
            logger.error(
                "No games available to play. Check API connection."
            )
        return

    try:
        rehydration = resolve_rehydration(args, games)
    except ValueError as e:
        logger.error(f"Cannot rehydrate: {e}")
        sys.exit(REHYDRATION_EXIT_CODE)

    # Start with Empty tags, "agent" and agent name will be added by the Swarm later
    tags: list[str] = []

    # Append user-provided tags if any
    if args.tags:
        user_tags = [tag.strip() for tag in args.tags.split(",")]
        tags.extend(user_tags)

    swarm = Swarm(
        ROOT_URL,
        games,
        tags=tags,
        config=args.config,
        rehydration=rehydration,
    )
    _swarm = swarm
    worker_errors: list[Exception] = []

    def run_swarm() -> None:
        try:
            swarm.main()
        except Exception as exc:
            worker_errors.append(exc)
            log_swarm_failure("Swarm worker", exc)
            swarm.request_shutdown()
            finish_swarm(swarm)

    agent_thread = threading.Thread(
        target=run_swarm, daemon=True
    )  # dies with the main thread
    agent_thread.start()

    # A timed join lets signal handlers run promptly on the main thread
    while agent_thread.is_alive():
        agent_thread.join(timeout=1)
    if any(a.exit_reason == ExitReason.REHYDRATION_ERROR for a in swarm.agents):
        sys.exit(REHYDRATION_EXIT_CODE)
    if worker_errors:
        error = worker_errors[0]
        sys.exit(2 if isinstance(error, SwarmPreflightError) else 1)


if __name__ == "__main__":
    os.environ["TESTING"] = "False"
    main()
