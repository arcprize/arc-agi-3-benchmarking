import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarking.agent import BenchmarkingAgent
from benchmarking.base import Agent, ExitReason
from benchmarking.recording import RunRecord, StepRecord, StepUsage
from benchmarking.runtime_models import ModelResponse, NormalizedUsage


def _model_response() -> ModelResponse:
    return ModelResponse(
        output_text="RESET",
        reasoning_text="restart",
        usage=NormalizedUsage(
            input_tokens=11,
            output_tokens=7,
            total_tokens=18,
            reasoning_tokens=3,
            cached_tokens=5,
            cache_write_tokens=2,
            cost=0.42,
            cost_details={"provider_cost": 0.42},
        ),
    )


@pytest.mark.unit
class TestRecordingModels:
    def test_step_usage_from_response_maps_chat_completion_token_fields(self):
        response = SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=123,
                completion_tokens=45,
                total_tokens=168,
                prompt_tokens_details=SimpleNamespace(
                    cached_tokens=7,
                    cache_write_tokens=3,
                ),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=11),
                model_extra={"cost": 0.75, "cost_details": {"provider_cost": 0.75}},
            )
        )

        usage = StepUsage.from_response(response)

        assert usage.prompt_tokens == 123
        assert usage.completion_tokens == 45
        assert usage.total_tokens == 168
        assert usage.cached_tokens == 7
        assert usage.cache_write_tokens == 3
        assert usage.reasoning_tokens == 11
        assert usage.cost == 0.75
        assert usage.cost_details == {"provider_cost": 0.75}

    @pytest.mark.parametrize(
        "model_response",
        [
            _model_response(),
            ModelResponse(
                output_text="RESET",
                reasoning_text=None,
                usage=NormalizedUsage(input_tokens=36, output_tokens=87, total_tokens=123),
            ),
        ],
    )
    def test_step_and_run_records_serialize_successfully(self, model_response):
        step = StepRecord(
            step=1,
            timestamp=datetime.now(timezone.utc),
            model="gpt-5.4",
            messages_sent=[{"role": "user", "content": "frame"}],
            assistant_response=model_response.output_text,
            reasoning=model_response.reasoning_text,
            parsed_action="RESET",
            usage=StepUsage.from_normalized_usage(model_response.usage),
        )
        run = RunRecord(
            run_id="run-id",
            game_id="game-id",
            agent_name="agent",
            model="gpt-5.4",
            started_at=datetime.now(timezone.utc),
            total_steps=1,
            total_usage=step.usage,
            run_dir="recordings/run-id",
        )

        step_json = step.model_dump_json()
        run_json = run.model_dump_json()

        assert '"assistant_response":"RESET"' in step_json
        assert f'"total_tokens":{model_response.usage.total_tokens}' in run_json

    def test_legacy_recording_files_omit_new_opt_in_fields(self, tmp_path):
        agent = BenchmarkingAgent.__new__(BenchmarkingAgent)
        agent.run_dir = str(tmp_path)
        agent.step_counter = 0
        agent.run_record = RunRecord(
            run_id="run-id",
            game_id="game-id",
            agent_name="agent",
            model="legacy-model",
            started_at=datetime.now(timezone.utc),
            run_dir=str(tmp_path),
        )
        step = StepRecord(
            step=1,
            timestamp=datetime.now(timezone.utc),
            model="legacy-model",
            messages_sent=[{"role": "user", "content": "frame"}],
            parsed_action="ACTION1",
        )

        agent._save_step(step)

        run_payload = json.loads((tmp_path / "run_meta.json").read_text())
        step_payload = json.loads((tmp_path / "step_001.json").read_text())
        assert "runtime" not in run_payload
        assert "request_record" not in step_payload
        assert "state_transition" not in step_payload
        assert "continuation" not in step_payload


@pytest.mark.unit
def test_cleanup_retry_does_not_repeat_successful_summary_or_metadata():
    agent = BenchmarkingAgent.__new__(BenchmarkingAgent)
    Agent.__init__(
        agent,
        card_id="card-1",
        game_id="game-1",
        agent_name="test-agent",
        ROOT_URL="https://example.com",
        record=False,
        arc_env=Mock(),
    )
    agent._cleanup_metadata_written = False
    agent._cleanup_summary_written = False
    agent._cleanup_exit_reason = None
    agent.run_record = SimpleNamespace(started_at=datetime.now(timezone.utc))
    agent._write_run_meta = Mock()
    agent._build_system_prompt = Mock(return_value="test prompt")
    agent._conversation_length = Mock(return_value=2)
    agent.token_counter = 0
    agent.recorder = Mock()
    agent.recorder.record.side_effect = [None, OSError("scorecard write failed"), None]
    scorecard = Mock()

    with pytest.raises(OSError, match="scorecard write failed"):
        agent.cleanup(scorecard)
    assert agent._cleanup is True
    assert agent._cleanup_summary_written is True
    assert agent._cleanup_scorecard_written is False
    agent.cleanup(scorecard)
    agent.cleanup(scorecard)

    agent._write_run_meta.assert_called_once()
    assert agent.recorder.record.call_count == 3
    records = [call.args[0] for call in agent.recorder.record.call_args_list]
    assert sum(isinstance(record, dict) for record in records) == 1
    assert records[1:] == [scorecard.get.return_value, scorecard.get.return_value]
    assert agent._cleanup is False
    assert agent._cleanup_scorecard_written is True


@pytest.mark.unit
def test_cleanup_refreshes_metadata_after_close_updates_exit_reason():
    agent = BenchmarkingAgent.__new__(BenchmarkingAgent)
    Agent.__init__(
        agent,
        card_id="card-1",
        game_id="game-1",
        agent_name="test-agent",
        ROOT_URL="https://example.com",
        record=False,
        arc_env=Mock(),
    )
    agent._cleanup_metadata_written = False
    agent._cleanup_summary_written = False
    agent._cleanup_exit_reason = None
    agent.run_record = SimpleNamespace(started_at=datetime.now(timezone.utc))
    agent._write_run_meta = Mock()
    agent._build_system_prompt = Mock(return_value="test prompt")
    agent._conversation_length = Mock(return_value=2)
    agent.token_counter = 0
    agent.recorder = Mock()
    agent.exit_reason = ExitReason.API_ERROR
    agent.cleanup(None)
    assert agent.run_record.outcome == "API_ERROR"
    agent.exit_reason = ExitReason.SCORECARD_CLOSED
    scorecard = Mock()
    agent.cleanup(scorecard)
    assert agent.run_record.outcome == "SCORECARD_CLOSED"
    assert agent._write_run_meta.call_count == 2
    assert agent.recorder.record.call_count == 2
