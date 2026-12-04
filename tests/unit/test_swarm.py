import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import requests
from requests import HTTPError
from requests.cookies import RequestsCookieJar

from benchmarking import swarm as swarm_module
from benchmarking.base import ExitReason
from benchmarking.swarm import Swarm


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch):
    monkeypatch.setattr(
        swarm_module, "time", SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: None)
    )


class DummyAgent:
    instances: list["DummyAgent"] = []

    def __init__(
        self,
        card_id: str,
        game_id: str,
        agent_name: str,
        ROOT_URL: str,
        record: bool,
        arc_env: str,
        config: str | None = None,
    ) -> None:
        self.card_id = card_id
        self.game_id = game_id
        self.agent_name = agent_name
        self.ROOT_URL = ROOT_URL
        self.record = record
        self.arc_env = arc_env
        self.config = config
        self.exit_reason = ExitReason.UNKNOWN
        self.main = Mock()
        self.cleanup = Mock()
        DummyAgent.instances.append(self)


class FakeArcade:
    def __init__(self, operation_mode=None) -> None:  # noqa: ANN001
        self.requested_operation_mode = operation_mode
        self.operation_mode = SimpleNamespace(ONLINE="online").ONLINE
        self.opened_tags: list[str] | None = None
        self.closed_card_id: str | None = None
        self.open_calls = 0
        self.close_calls: list[str] = []
        self.close_errors: list[Exception] = []
        self.jar_at_close: list[dict[str, str]] = []
        self.open_gate: threading.Event | None = None
        self.close_gate: threading.Event | None = None
        self.opening = threading.Event()
        self.closing = threading.Event()
        self._cookie_lock = threading.Lock()
        self._master_cookie_jar = RequestsCookieJar()

    def make(self, game_id: str, scorecard_id: str) -> str:
        return f"env:{game_id}:{scorecard_id}"

    def open_scorecard(self, tags: list[str]) -> str:
        self.open_calls += 1
        self.opening.set()
        if self.open_gate is not None:
            self.open_gate.wait(5)
        self.opened_tags = tags
        return "card-123"

    def close_scorecard(self, card_id: str) -> Mock:
        self.close_calls.append(card_id)
        self.jar_at_close.append(self._master_cookie_jar.get_dict())
        self.closing.set()
        if self.close_gate is not None:
            self.close_gate.wait(5)
        if self.close_errors:
            raise self.close_errors.pop(0)
        self.closed_card_id = card_id
        scorecard = Mock()
        scorecard.model_dump.return_value = {"card_id": card_id}
        return scorecard


class FakeThread:
    instances: list["FakeThread"] = []

    def __init__(self, target, daemon: bool) -> None:  # noqa: ANN001
        self.target = target
        self.daemon = daemon
        self.started = False
        self.joined = False
        FakeThread.instances.append(self)

    def start(self) -> None:
        self.started = True
        self.target()

    def join(self) -> None:
        self.joined = True


@pytest.mark.unit
class TestSwarm:
    def setup_method(self) -> None:
        DummyAgent.instances.clear()
        FakeThread.instances.clear()

    def test_swarm_init_registers_agent_and_tags(self):
        with (
            patch("benchmarking.swarm.BenchmarkingAgent", DummyAgent),
            patch("benchmarking.swarm.Arcade", FakeArcade),
        ):
            swarm = Swarm(
                ROOT_URL="https://example.com",
                games=["game1", "game2"],
                tags=["experiment"],
            )

        assert swarm.agent_name == "benchmarkingagent"
        assert swarm.agent_class is DummyAgent
        assert swarm.GAMES == ["game1", "game2"]
        assert swarm.tags == ["experiment", "agent", "benchmarkingagent"]
        assert swarm.headers["Accept"] == "application/json"

    def test_main_creates_agents_threads_and_closes_scorecard(self):
        with (
            patch("benchmarking.swarm.BenchmarkingAgent", DummyAgent),
            patch("benchmarking.swarm.Arcade", FakeArcade),
            patch("benchmarking.swarm.Thread", FakeThread),
        ):
            swarm = Swarm(
                ROOT_URL="https://example.com",
                games=["game1", "game2", "game3"],
                config="openai-gpt-5.4-openrouter",
            )

            scorecard = swarm.main()

        assert scorecard is not None
        assert len(DummyAgent.instances) == 3
        assert [agent.game_id for agent in DummyAgent.instances] == [
            "game1",
            "game2",
            "game3",
        ]
        assert all(agent.card_id == "card-123" for agent in DummyAgent.instances)
        assert all(agent.record is True for agent in DummyAgent.instances)
        assert all(
            agent.config == "openai-gpt-5.4-openrouter"
            for agent in DummyAgent.instances
        )
        assert all(agent.main.call_count == 1 for agent in DummyAgent.instances)
        assert all(thread.started for thread in FakeThread.instances)
        assert all(thread.joined for thread in FakeThread.instances)
        assert all(agent.cleanup.call_count == 1 for agent in DummyAgent.instances)


@pytest.mark.unit
@pytest.mark.parametrize("persistent_failure", [False, True])
def test_cleanup_failure_does_not_block_later_agents(caplog, persistent_failure):
    swarm = _make_swarm()
    first, second, third = Mock(), Mock(), Mock()
    failure = RuntimeError("cleanup-secret")
    failure.__cause__ = RuntimeError("cleanup-cause-secret")
    second.cleanup.side_effect = failure if persistent_failure else [failure, None]
    swarm.agents = [first, second, third]
    scorecard = Mock()
    with pytest.raises(RuntimeError, match="Cleanup failed for 1 resource"):
        swarm.cleanup(scorecard)
    first.cleanup.assert_called_once_with(scorecard)
    third.cleanup.assert_called_once_with(scorecard)

    if persistent_failure:
        with pytest.raises(RuntimeError, match="Cleanup failed for 1 resource"):
            swarm.cleanup(scorecard)
    else:
        swarm.cleanup(scorecard)
        swarm.cleanup(scorecard)
    first.cleanup.assert_called_once_with(scorecard)
    assert second.cleanup.call_count == 2
    third.cleanup.assert_called_once_with(scorecard)
    assert "Agent 2 cleanup failed (exception=RuntimeError" in caplog.text
    assert "secret" not in caplog.text


@pytest.mark.unit
def test_cleanup_has_one_owner_across_threads():
    swarm = _make_swarm()
    agent = Mock()
    swarm.agents = [agent]
    entered = threading.Event()
    release = threading.Event()
    second_entered = threading.Event()

    def slow_cleanup(_scorecard):
        entered.set()
        assert release.wait(3)

    def second_cleanup():
        second_entered.set()
        swarm.cleanup()

    agent.cleanup.side_effect = slow_cleanup
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(swarm.cleanup)
        try:
            assert entered.wait(1)
            second = executor.submit(second_cleanup)
            assert second_entered.wait(1)
        finally:
            release.set()
        first.result(timeout=3)
        second.result(timeout=3)
    agent.cleanup.assert_called_once_with(None)


@pytest.mark.unit
def test_same_thread_cleanup_reentry_does_not_repeat_agent_cleanup():
    swarm = _make_swarm()
    agent = Mock()
    swarm.agents = [agent]
    agent.cleanup.side_effect = lambda scorecard: swarm.cleanup(scorecard)
    swarm.cleanup()
    swarm.cleanup()
    agent.cleanup.assert_called_once_with(None)


@pytest.mark.unit
def test_toolkit_scorecard_open_uses_a_bounded_http_request():
    from arc_agi import Arcade, OperationMode

    arcade = Arcade.__new__(Arcade)
    arcade._lock = threading.Lock()
    arcade._cookie_lock = threading.Lock()
    arcade._master_cookie_jar = RequestsCookieJar()
    arcade.operation_mode = OperationMode.ONLINE
    arcade.arc_base_url = "https://example.com"
    arcade.arc_api_key = "test-key"
    arcade.logger = Mock()
    arcade._session = Mock()
    arcade._session.cookies = RequestsCookieJar()
    arcade._session.post.return_value.json.return_value = {"card_id": "card-123"}

    assert arcade.open_scorecard(tags=["test"]) == "card-123"
    # Shutdown allows this in-flight open to finish before a separate close.
    assert arcade._session.post.call_args.kwargs["timeout"] == 10


@pytest.mark.unit
def test_late_scorecard_and_updated_reason_revisit_finalized_agents():
    swarm = _make_swarm()
    agent = Mock(exit_reason=ExitReason.API_ERROR)
    swarm.agents = [agent]
    swarm.cleanup(None)
    agent.exit_reason = ExitReason.SCORECARD_CLOSED
    scorecard = Mock()
    swarm.cleanup(scorecard)
    swarm.cleanup(scorecard)
    assert [call.args[0] for call in agent.cleanup.call_args_list] == [None, scorecard]


@pytest.mark.unit
class TestSwarmConnectionPreflight:
    def setup_method(self):
        DummyAgent.instances.clear()

    @pytest.mark.parametrize("entrypoint", ["main", "open_scorecard"])
    @pytest.mark.parametrize("config", [None, ""])
    def test_model_backed_run_requires_config_before_remote_state(
        self, entrypoint, config
    ):
        swarm = _make_swarm()
        swarm.agent_class = swarm_module.BenchmarkingAgent
        swarm.config = config
        make_environment = Mock()
        swarm._arc.make = make_environment
        with pytest.raises(
            swarm_module.SwarmPreflightError, match="No model config specified"
        ):
            getattr(swarm, entrypoint)()
        assert swarm._arc.open_calls == 0
        make_environment.assert_not_called()
        assert swarm.card_id is None

    @pytest.mark.parametrize("entrypoint", ["main", "open_scorecard"])
    @pytest.mark.parametrize("invalid_setting", ["tls", "proxy"])
    def test_programmatic_preflight_precedes_remote_state(
        self, monkeypatch, tmp_path, entrypoint, invalid_setting
    ):
        from benchmarking import google_http

        swarm = _make_swarm()
        swarm.agent_class = swarm_module.BenchmarkingAgent
        swarm.config = "gemini-test"
        monkeypatch.setattr(
            swarm_module,
            "get_model_config",
            lambda _id: {
                "runtime": {"sdk": "google-genai"},
                "client": {"api_key_env": "TEST_GOOGLE_KEY"},
            },
        )
        monkeypatch.setenv("TEST_GOOGLE_KEY", "test-key")
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
        monkeypatch.delenv("SSL_CERT_DIR", raising=False)
        monkeypatch.setattr(google_http, "get_environment_proxies", dict)
        if invalid_setting == "tls":
            monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path / "missing"))
            expected = "SSL_CERT_DIR"
        else:
            monkeypatch.setattr(
                google_http,
                "get_environment_proxies",
                lambda: {
                    "https://": "ftp://proxy.invalid:8080",
                },
            )
            expected = "HTTPS_PROXY"
        make_environment = Mock()
        swarm._arc.make = make_environment
        with pytest.raises(swarm_module.SwarmPreflightError, match=expected):
            getattr(swarm, entrypoint)()
        assert swarm._arc.open_calls == 0
        make_environment.assert_not_called()
        assert swarm.card_id is None
        assert DummyAgent.instances == []

    def test_custom_agent_config_keeps_its_existing_contract(self, monkeypatch):
        swarm = _make_swarm()
        swarm.config = "custom-agent-setting"

        def unexpected_config_lookup(*_args):
            pytest.fail("Custom agents need not use the benchmarking model catalog")

        monkeypatch.setattr(swarm_module, "get_model_config", unexpected_config_lookup)
        assert swarm.open_scorecard() == "card-123"

    def test_shutdown_during_preflight_prevents_open(self, monkeypatch):
        swarm = _make_swarm()
        swarm.agent_class = swarm_module.BenchmarkingAgent
        swarm.config = "test-config"
        monkeypatch.setattr(
            swarm_module,
            "get_model_config",
            lambda _id: {
                "runtime": {"sdk": "google-genai"},
                "client": {},
            },
        )

        def request_shutdown_during_validation(**_kwargs):
            assert not swarm._card_lock.locked()
            swarm.request_shutdown()

        monkeypatch.setattr(
            swarm_module,
            "validate_model_credentials",
            request_shutdown_during_validation,
        )
        assert swarm.main() is None
        assert swarm._arc.open_calls == 0
        assert DummyAgent.instances == []


def _http_error(status_code: int) -> HTTPError:
    response = SimpleNamespace(status_code=status_code)
    return HTTPError(response=response)


class _ExitAgent:
    """Minimal agent stub exposing only what close_scorecard reads."""

    def __init__(self, exit_reason: ExitReason) -> None:
        self.exit_reason = exit_reason
        self.agent_name = "agent"
        self.game_id = "game"
        self.arc_env: object = None


def _make_swarm(games: list[str] | None = None) -> Swarm:
    with (
        patch("benchmarking.swarm.BenchmarkingAgent", DummyAgent),
        patch("benchmarking.swarm.Arcade", FakeArcade),
    ):
        return Swarm(ROOT_URL="https://example.com", games=games or ["game1"])


def _outcome_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("SHUTDOWN:")]


def _swarm_with_agents(agents: list[_ExitAgent], close_error: HTTPError) -> Swarm:
    swarm = _make_swarm()
    swarm.agents = agents
    swarm.card_id = "card-123"
    swarm._arc.close_scorecard = Mock(side_effect=close_error)
    return swarm


@pytest.mark.unit
class TestSwarmCloseScorecard:
    @pytest.fixture(autouse=True)
    def _info_logs(self, caplog):
        caplog.set_level(logging.INFO)

    @pytest.mark.parametrize("status", [404, 500])
    def test_close_and_existence_errors_do_not_log_raw_exceptions(
        self, monkeypatch, caplog, status
    ):
        error = _http_error(status)
        error.args = ("https://user:close-secret@host.invalid/?key=token",)
        error.__cause__ = RuntimeError("close-cause-secret")
        swarm = _swarm_with_agents([_ExitAgent(ExitReason.API_ERROR)], error)
        lookup_error = requests.RequestException("lookup-secret")
        session = Mock()
        session.get.side_effect = lookup_error
        monkeypatch.setattr(
            requests,
            "Session",
            lambda: MagicMock(
                __enter__=Mock(return_value=session), __exit__=Mock(return_value=False)
            ),
        )
        assert swarm.close_scorecard() is None
        assert "secret" not in caplog.text
        assert "host.invalid" not in caplog.text
        assert f"http_status={status}" in caplog.text
        if status == 404:
            assert "Scorecard existence check failed" in caplog.text

    def test_idle_closed_scorecard_reclassifies_only_api_error_agents(self, caplog):
        api_agent = _ExitAgent(ExitReason.API_ERROR)
        win_agent = _ExitAgent(ExitReason.GAME_WIN)
        swarm = _swarm_with_agents([api_agent, win_agent], _http_error(404))

        with patch.object(Swarm, "_scorecard_exists", return_value=True):
            result = swarm.close_scorecard()

        assert result is None
        assert api_agent.exit_reason is ExitReason.SCORECARD_CLOSED
        assert win_agent.exit_reason is ExitReason.GAME_WIN
        assert _outcome_lines(caplog) == [
            "SHUTDOWN: closed scorecard card-123 (closed by server)"
        ]

    def test_404_but_scorecard_absent_reraises_and_keeps_reasons(self, caplog):
        api_agent = _ExitAgent(ExitReason.API_ERROR)
        swarm = _swarm_with_agents([api_agent], _http_error(404))

        with patch.object(Swarm, "_scorecard_exists", return_value=False):
            swarm.close_scorecard()

        assert api_agent.exit_reason is ExitReason.API_ERROR
        assert _outcome_lines(caplog) == [
            "SHUTDOWN: scorecard close failed (exception=HTTPError, http_status=404)"
        ]

    def test_non_404_error_reraises_without_existence_check(self, caplog):
        api_agent = _ExitAgent(ExitReason.API_ERROR)
        swarm = _swarm_with_agents([api_agent], _http_error(500))

        with patch.object(Swarm, "_scorecard_exists") as exists:
            swarm.close_scorecard()

        exists.assert_not_called()
        assert api_agent.exit_reason is ExitReason.API_ERROR
        assert len(_outcome_lines(caplog)) == 1


class FakeRemoteEnv:
    def __init__(self, jar: RequestsCookieJar) -> None:
        self._master_cookie_jar = jar


@pytest.mark.unit
class TestSwarmShutdown:
    @pytest.fixture(autouse=True)
    def _setup(self, caplog):
        caplog.set_level(logging.INFO)
        DummyAgent.instances.clear()
        FakeThread.instances.clear()

    def test_shutdown_before_open_never_opens(self, caplog):
        swarm = _make_swarm()
        swarm.request_shutdown()

        assert swarm.close_scorecard() is None
        with patch("benchmarking.swarm.Thread", FakeThread):
            assert swarm.main() is None

        assert swarm._arc.open_calls == 0
        assert swarm._arc.close_calls == []
        assert DummyAgent.instances == []
        assert _outcome_lines(caplog) == ["SHUTDOWN: no scorecard opened"]

    def test_shutdown_during_open_closes_once_opened(self, caplog):
        swarm = _make_swarm()
        arc = swarm._arc
        arc.open_gate = threading.Event()
        results: list[object] = []

        main_thread = threading.Thread(target=lambda: results.append(swarm.main()))
        main_thread.start()
        assert arc.opening.wait(5)

        swarm.request_shutdown()
        closer = threading.Thread(target=lambda: results.append(swarm.close_scorecard()))
        closer.start()
        arc.open_gate.set()
        main_thread.join(5)
        closer.join(5)

        assert arc.close_calls == ["card-123"]
        assert DummyAgent.instances == []
        assert _outcome_lines(caplog) == ["SHUTDOWN: closed scorecard card-123"]

    def test_shutdown_mid_run_shares_close_with_normal_path(self, caplog):
        swarm = _make_swarm(["game1", "game2"])
        shutdown_results: list[object] = []

        def shut_down() -> None:
            # FakeThread runs agents inline, so this is mid-run on the agent thread.
            if not shutdown_results:
                swarm.request_shutdown()
                shutdown_results.append(swarm.close_scorecard())

        class ShutdownAgent(DummyAgent):
            def __init__(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
                super().__init__(*args, **kwargs)
                self.main = Mock(side_effect=shut_down)

        swarm.agent_class = ShutdownAgent
        with patch("benchmarking.swarm.Thread", FakeThread):
            final = swarm.main()

        assert swarm._arc.close_calls == ["card-123"]
        assert final is shutdown_results[0] is not None
        assert _outcome_lines(caplog) == ["SHUTDOWN: closed scorecard card-123"]

    def test_second_close_waits_for_close_in_progress(self, caplog):
        swarm = _make_swarm()
        arc = swarm._arc
        swarm.open_scorecard()
        arc.close_gate = threading.Event()
        results: list[object] = []

        first = threading.Thread(target=lambda: results.append(swarm.close_scorecard()))
        first.start()
        assert arc.closing.wait(5)
        second = threading.Thread(target=lambda: results.append(swarm.close_scorecard()))
        second.start()
        arc.close_gate.set()
        first.join(5)
        second.join(5)

        assert arc.close_calls == ["card-123"]
        assert len(results) == 2 and results[0] is results[1] is not None
        assert _outcome_lines(caplog) == ["SHUTDOWN: closed scorecard card-123"]

    def test_transient_close_error_is_retried(self, caplog):
        swarm = _make_swarm()
        swarm.open_scorecard()
        agent = _ExitAgent(ExitReason.GAME_WIN)
        swarm.agents = [agent]
        swarm._arc.close_errors = [requests.ConnectionError("reset")]

        assert swarm.close_scorecard() is not None

        assert swarm._arc.close_calls == ["card-123", "card-123"]
        assert agent.exit_reason is ExitReason.GAME_WIN
        assert _outcome_lines(caplog) == ["SHUTDOWN: closed scorecard card-123"]

    def test_close_gives_up_when_retries_exhausted(self, caplog):
        swarm = _make_swarm()
        swarm.open_scorecard()
        swarm._arc.close_errors = [requests.Timeout("slow")] * 10

        assert swarm.close_scorecard() is None

        assert len(swarm._arc.close_calls) == 3  # first attempt plus two retries
        assert _outcome_lines(caplog) == [
            "SHUTDOWN: scorecard close failed (exception=Timeout, http_status=None)"
        ]

    def test_close_uses_fresh_agent_cookies(self):
        swarm = _make_swarm()
        swarm.open_scorecard()
        swarm._arc._master_cookie_jar.set("sticky", "stale")
        env_jar = RequestsCookieJar()
        env_jar.set("sticky", "fresh")
        agent = _ExitAgent(ExitReason.GAME_WIN)
        agent.arc_env = FakeRemoteEnv(env_jar)
        swarm.agents = [agent]

        with patch("benchmarking.swarm.RemoteEnvironmentWrapper", FakeRemoteEnv):
            swarm.close_scorecard()

        assert swarm._arc.jar_at_close == [{"sticky": "fresh"}]


class DummyRehydratingAgent(DummyAgent):
    def __init__(self, *args, rehydration=None, **kwargs) -> None:  # noqa: ANN001, ANN002, ANN003
        super().__init__(*args, **kwargs)
        self.rehydration = rehydration


@pytest.mark.unit
class TestSwarmRehydration:
    def setup_method(self) -> None:
        DummyAgent.instances.clear()
        FakeThread.instances.clear()

    def test_forwards_rehydration_to_agent(self):
        prepared = object()
        with (
            patch("benchmarking.swarm.BenchmarkingAgent", DummyRehydratingAgent),
            patch("benchmarking.swarm.Arcade", FakeArcade),
            patch("benchmarking.swarm.Thread", FakeThread),
        ):
            Swarm(
                ROOT_URL="https://example.com", games=["ls20-abc"], rehydration=prepared
            ).main()

        assert [agent.rehydration for agent in DummyAgent.instances] == [prepared]
