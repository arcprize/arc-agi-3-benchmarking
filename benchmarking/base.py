import json
import logging
import os
import time
from abc import ABC, abstractmethod
from enum import Enum
from threading import RLock
from typing import Optional

from arc_agi import EnvironmentWrapper
from arc_agi.scorecard import EnvironmentScorecard
from arcengine import FrameData, FrameDataRaw, GameAction, GameState
from pydantic import ValidationError

from .recorder import Recorder

logger = logging.getLogger()

class ExitReason(str, Enum):
    UNKNOWN           = "UNKNOWN"
    GAME_WIN          = "GAME_WIN"
    ACTION_BUDGET     = "ACTION_BUDGET"
    TIME_BUDGET       = "TIME_BUDGET"
    SCORECARD_CLOSED  = "SCORECARD_CLOSED"
    API_ERROR         = "API_ERROR"
    AGENT_ERROR       = "AGENT_ERROR"
    REHYDRATION_ERROR = "REHYDRATION_ERROR"
    SHUTDOWN         = "SHUTDOWN"

class Agent(ABC):
    """Interface for an agent that plays one ARC-AGI-3 game."""

    MAX_ACTIONS: int = 80  # to avoid looping forever if agent doesnt exit
    # Wall-clock budget for a single run. Defaults to 12 hours; override per
    # model via the agent config's MAX_RUNTIME_SECONDS field.
    MAX_RUNTIME_SECONDS: float = 12 * 60 * 60
    ROOT_URL: str

    action_counter: int = 0
    _timed_out: bool = False

    timer: float = 0
    # Wall-clock seconds already spent in a prior session (rehydration).
    _elapsed_offset_seconds: float = 0.0
    agent_name: str
    card_id: str
    game_id: str
    guid: str
    frames: list[FrameData]

    recorder: Recorder
    headers: dict[str, str]
    arc_env: EnvironmentWrapper
    _previous_action: Optional[GameAction]

    exit_reason: ExitReason

    def __init__(
        self,
        card_id: str,
        game_id: str,
        agent_name: str,
        ROOT_URL: str,
        record: bool,
        arc_env: EnvironmentWrapper,
        config: Optional[str] = None,
    ) -> None:
        self.ROOT_URL = ROOT_URL
        self.card_id = card_id
        self.game_id = game_id
        self.guid = ""
        self.agent_name = agent_name
        self.config = config
        self.frames = [FrameData(levels_completed=0)]
        self._cleanup = True
        self._shutdown_requested = False
        self._cleanup_scorecard_written = False
        self._cleanup_lock = RLock()
        if record:
            self.start_recording()
        self.headers = {
            "X-API-Key": os.getenv("ARC_API_KEY", ""),
            "Accept": "application/json",
        }
        self.arc_env = arc_env
        self._previous_action = None
        self.exit_reason = ExitReason.UNKNOWN

    def request_shutdown(self) -> None:
        """Stop at the next action boundary without waiting for a model request."""
        self._shutdown_requested = True

    def main(self) -> None:
        """The main agent loop. Play the game_id until finished, then exits."""
        self.timer = time.time() - self._elapsed_offset_seconds
        taking_action = False
        try:
            while True:
                # Finalization waits for any active turn to release this lock.
                with self._cleanup_lock:
                    if self._shutdown_requested:
                        self.exit_reason = ExitReason.SHUTDOWN
                        break
                    if (
                        self.is_done(self.frames, self.frames[-1])
                        or self.action_counter > self.MAX_ACTIONS
                    ):
                        break
                    if (time.time() - self.timer) >= self.MAX_RUNTIME_SECONDS:
                        self._timed_out = True
                        logger.info(
                            f"{self.game_id} - Exiting: agent reached "
                            f"MAX_RUNTIME_SECONDS of {self.MAX_RUNTIME_SECONDS}, "
                            f"took {self.seconds} seconds ({self.fps} average fps)"
                        )
                        self.exit_reason = ExitReason.TIME_BUDGET
                        break
                    latest_frame = self._convert_raw_frame_data(
                        self.arc_env.observation_space if self.arc_env else None
                    )
                    action = self._resolve_action(self.frames, latest_frame)
                    if self._shutdown_requested:
                        self.exit_reason = ExitReason.SHUTDOWN
                        break
                    taking_action = True
                    if frame := self.take_action(action):
                        self.append_frame(frame)
                        logger.info(
                            f"{self.game_id} - {action.name}: count {self.action_counter}, levels completed {frame.levels_completed}, avg fps {self.fps})"
                        )
                    taking_action = False
                    self.action_counter += 1
                    self._after_action(frame)
                    if self._shutdown_requested:
                        self.exit_reason = ExitReason.SHUTDOWN
                        break
        except Exception:
            if self._shutdown_requested:
                self.exit_reason = ExitReason.SHUTDOWN
            else:
                self.exit_reason = (
                    ExitReason.API_ERROR if taking_action else ExitReason.AGENT_ERROR
                )
                raise

        if (
            self.exit_reason == ExitReason.UNKNOWN
            and self.action_counter >= self.MAX_ACTIONS
        ):
            self.exit_reason = ExitReason.ACTION_BUDGET
        self.cleanup()

    @property
    def state(self) -> GameState:
        return self.frames[-1].state

    @property
    def levels_completed(self) -> int:
        return self.frames[-1].levels_completed  # type: ignore[no-any-return]

    @property
    def seconds(self) -> float:
        return (time.time() - self.timer) * 100 // 1 / 100

    @property
    def fps(self) -> float:
        if self.action_counter == 0:
            return 0.0
        elapsed_time = max(self.seconds, 0.1)
        return round(self.action_counter / elapsed_time, 2)

    @property
    def name(self) -> str:
        n = self.__class__.__name__.lower()
        return f"{self.game_id}.{n}"

    def start_recording(self) -> None:
        self.recorder = Recorder(prefix=self.name)
        logger.info(
            f"created new recording for {self.name} into {self.recorder.filename}"
        )

    def append_frame(self, frame: FrameData) -> None:
        self.frames.append(frame)
        if frame.guid:
            self.guid = frame.guid
        if hasattr(self, "recorder"):
            self.recorder.record(json.loads(frame.model_dump_json()))

    def is_reset_a_valid_action(self) -> bool:
        return self.action_counter > 0 and self._previous_action != GameAction.RESET

    def _resolve_action(
        self,
        frames: list[FrameData],
        latest_frame: FrameData,
    ) -> GameAction:
        forced_action = self._forced_action_for_frame(latest_frame)
        if forced_action is not None:
            self._record_forced_action_observation(frames, latest_frame, forced_action)
            return forced_action
        return self.choose_action(frames, latest_frame)

    @staticmethod
    def _forced_action_for_frame(latest_frame: FrameData) -> Optional[GameAction]:
        if latest_frame.state in (GameState.GAME_OVER, GameState.NOT_PLAYED):
            return GameAction.RESET
        return None

    def _record_forced_action_observation(
        self,
        frames: list[FrameData],
        latest_frame: FrameData,
        forced_action: GameAction,
    ) -> None:
        return None

    def _after_action(self, frame: Optional[FrameData]) -> None:
        """Called once per loop iteration after the action is counted.

        ``frame`` is None when the action produced no valid frame.
        """
        return None

    def do_action_request(self, action: GameAction) -> FrameData:
        data = action.action_data.model_dump()

        raw = self.arc_env.step(
            action,
            data=data,
            reasoning=data["reasoning"] if "reasoning" in data else {},
        )
        self._previous_action = action

        return self._convert_raw_frame_data(raw)

    def _convert_raw_frame_data(self, raw: FrameDataRaw | None) -> FrameData:
        if raw is None:
            raise ValueError("Received None frame data from environment")
        frame_kwargs = {
            "game_id": raw.game_id,
            "frame": [arr.tolist() for arr in raw.frame],
            "state": raw.state,
            "levels_completed": raw.levels_completed,
            "win_levels": raw.win_levels,
            "guid": raw.guid,
            "full_reset": raw.full_reset,
            "available_actions": raw.available_actions,
        }
        if raw.action_input is not None:
            frame_kwargs["action_input"] = raw.action_input
        return FrameData(**frame_kwargs)

    def take_action(self, action: GameAction) -> Optional[FrameData]:
        """Submits the specific action and gets the next frame."""
        frame_data = self.do_action_request(action)
        try:
            frame = FrameData.model_validate(frame_data)
        except ValidationError as e:
            logger.warning(f"Incoming frame data did not validate: {e}")
            return None
        return frame

    def cleanup(self, scorecard: Optional[EnvironmentScorecard] = None) -> None:
        """Called after main loop is finished."""
        with self._cleanup_lock:
            if (
                hasattr(self, "recorder")
                and scorecard
                and not self._cleanup_scorecard_written
            ):
                self.recorder.record(scorecard.get(self.game_id))
                self._cleanup_scorecard_written = True
            if self._cleanup:
                if hasattr(self, "recorder"):
                    logger.info(
                        f"recording for {self.name} is available in {self.recorder.filename}"
                    )
                if self.action_counter >= self.MAX_ACTIONS:
                    logger.info(
                        f"Exiting: agent reached MAX_ACTIONS of {self.MAX_ACTIONS}, took {self.seconds} seconds ({self.fps} average fps)"
                    )
                else:
                    logger.info(
                        f"Finishing: agent took {self.action_counter} actions, took {self.seconds} seconds ({self.fps} average fps)"
                    )

                self._cleanup = False  # Failed recording writes must remain retryable.

    @abstractmethod
    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        """Decide if the agent is done playing or not."""
        raise NotImplementedError

    @abstractmethod
    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        """Choose which action the Agent should take, fill in any arguments, and return it."""
        raise NotImplementedError
