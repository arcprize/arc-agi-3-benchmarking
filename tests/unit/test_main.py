import logging
import signal
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

import main as cli_main
from benchmarking import runtime_clients


@pytest.fixture(autouse=True)
def clear_anthropic_wif_environment(monkeypatch):
    for name in runtime_clients.ANTHROPIC_WIF_REQUIRED_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.unit
class TestMainCliHelpers:
    @pytest.mark.parametrize(
        "sdk", ["openai-python", "anthropic-python", "google-genai"]
    )
    def test_provider_preflight_errors_exit_nonzero_without_remote_state(
        self, monkeypatch, tmp_path, sdk
    ):
        from benchmarking import google_http

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("sys.argv", ["main.py", "--config", "test-config"])
        monkeypatch.setattr(cli_main.signal, "signal", lambda *_args: None)
        monkeypatch.setattr(
            cli_main, "print_requested_resource_lists", lambda *a, **k: False
        )
        monkeypatch.setattr(
            cli_main,
            "get_model_config",
            lambda _id: {
                "runtime": {"sdk": sdk},
                "client": {"api_key_env": "TEST_PROVIDER_KEY"},
            },
        )
        if sdk == "google-genai":
            monkeypatch.delenv("SSL_CERT_FILE", raising=False)
            monkeypatch.delenv("SSL_CERT_DIR", raising=False)
            monkeypatch.setenv("TEST_PROVIDER_KEY", "test-key")
            monkeypatch.setattr(
                google_http,
                "get_environment_proxies",
                lambda: {
                    "https://": "ftp://username:proxy-secret@proxy.invalid:8080",
                },
            )
        else:
            monkeypatch.delenv("TEST_PROVIDER_KEY", raising=False)
        fetch_games = MagicMock()
        swarm = MagicMock()
        monkeypatch.setattr(cli_main, "fetch_available_games", fetch_games)
        monkeypatch.setattr(cli_main, "Swarm", swarm)
        root = logging.getLogger()
        original_handlers = root.handlers[:]
        original_level = root.level
        try:
            with pytest.raises(SystemExit) as exc_info:
                cli_main.main()
            assert exc_info.value.code == 2
            fetch_games.assert_not_called()
            swarm.assert_not_called()
            logged = (tmp_path / "logs.log").read_text()
            assert "proxy-secret" not in logged
            expected_setting = (
                "HTTPS_PROXY" if sdk == "google-genai" else "TEST_PROVIDER_KEY"
            )
            assert expected_setting in logged
        finally:
            for handler in root.handlers[:]:
                if handler not in original_handlers:
                    root.removeHandler(handler)
                    handler.close()
            root.setLevel(original_level)

    @pytest.mark.parametrize(
        "invalid_tls", ["directory", "missing-file", "invalid-file"]
    )
    def test_invalid_gemini_tls_exits_before_any_remote_state(
        self, monkeypatch, tmp_path, caplog, invalid_tls
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "sys.argv", ["main.py", "--config", "gemini-test", "--game", "ls20"]
        )
        monkeypatch.setattr(cli_main.signal, "signal", lambda *_args: None)
        monkeypatch.setattr(
            cli_main, "print_requested_resource_lists", lambda *a, **k: False
        )
        monkeypatch.setattr(
            cli_main,
            "get_model_config",
            lambda _id: {
                "runtime": {"sdk": "google-genai"},
                "client": {"api_key_env": "TEST_GOOGLE_KEY"},
            },
        )
        monkeypatch.setenv("TEST_GOOGLE_KEY", "test-key")
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
        monkeypatch.delenv("SSL_CERT_DIR", raising=False)
        target = tmp_path / "invalid-ca"
        variable = "SSL_CERT_DIR" if invalid_tls == "directory" else "SSL_CERT_FILE"
        if invalid_tls == "invalid-file":
            target.write_text("not a certificate")
        monkeypatch.setenv(variable, str(target))
        fetch_games = MagicMock()
        swarm = MagicMock()
        monkeypatch.setattr(cli_main, "fetch_available_games", fetch_games)
        monkeypatch.setattr(cli_main, "Swarm", swarm)
        root = logging.getLogger()
        original_handlers = root.handlers[:]
        original_level = root.level
        try:
            with pytest.raises(SystemExit) as exc_info:
                cli_main.main()
            assert exc_info.value.code == 2
            assert variable in caplog.text
            fetch_games.assert_not_called()
            swarm.assert_not_called()
        finally:
            for handler in root.handlers[:]:
                if handler not in original_handlers:
                    root.removeHandler(handler)
                    handler.close()
            root.setLevel(original_level)

    def test_gemini_diagnostics_are_present_after_log_reinitialization(
        self, monkeypatch, tmp_path
    ):
        from benchmarking import google_http

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("sys.argv", ["main.py", "--list-configs"])
        monkeypatch.setattr(
            cli_main, "print_requested_resource_lists", lambda *a, **k: True
        )
        monkeypatch.setattr(cli_main.signal, "signal", lambda *_args: None)
        root = logging.getLogger()
        original_handlers = root.handlers[:]
        original_level = root.level

        def emit_diagnostics():
            google_http._keepalive_socket_options()
            google_http._log_live_settings(2, ("(1, 9, 60)",))
            google_http._log_live_option_failure(2, (1, 9), 13)

        try:
            google_http.reset_diagnostics()
            emit_diagnostics()  # Populate caches before the CLI's file exists.
            for _ in range(2):
                try:
                    cli_main.main()
                    emit_diagnostics()
                    emit_diagnostics()
                    logged = (tmp_path / "logs.log").read_text()
                    assert (
                        logged.count("Gemini keepalive candidate socket options") == 1
                    )
                    assert logged.count("Gemini applied keepalive socket options") == 1
                    assert logged.count("Gemini live socket option rejected") == 1
                finally:
                    for handler in root.handlers[:]:
                        if handler not in original_handlers:
                            root.removeHandler(handler)
                            handler.close()
        finally:
            root.setLevel(original_level)
            google_http.reset_diagnostics()

    def test_build_parser_supports_runtime_flags(self):
        args = cli_main.build_parser().parse_args(["--config", "openai-gpt-5.4-openrouter"])

        assert args.list_games is False
        assert args.list_configs is False
        assert args.config == "openai-gpt-5.4-openrouter"

    def test_list_model_config_ids_reads_checked_in_configs(self):
        configs = cli_main.list_model_config_ids()

        assert "openai-gpt-5.4-openrouter" in configs
        assert "anthropic-opus-4-7-medium" in configs
        assert "anthropic-opus-4-7-low-thinking" in configs

    def test_validate_required_model_credentials_uses_selected_config_env(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

        cli_main.validate_required_model_credentials("openai-gpt-5.4-openrouter")

    def test_validate_required_model_credentials_uses_agent_model_config_id_when_config_omitted(
        self, monkeypatch
    ):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        monkeypatch.setattr(
            cli_main.BenchmarkingAgent,
            "MODEL_CONFIG_ID",
            "openai-gpt-5.4-openrouter",
        )

        cli_main.validate_required_model_credentials(None)

    def test_validate_required_model_credentials_rejects_blank_values(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "   ")

        with pytest.raises(ValueError, match="No OPENROUTER_API_KEY set"):
            cli_main.validate_required_model_credentials("openai-gpt-5.4-openrouter")

    def test_validate_required_model_credentials_lists_available_configs_for_unknown_id(
        self,
    ):
        with pytest.raises(ValueError) as exc_info:
            cli_main.validate_required_model_credentials("does-not-exist")

        message = str(exc_info.value)
        assert "Model config 'does-not-exist' not found" in message
        assert "Available configs:" in message
        assert "openai-gpt-5.4-openrouter" in message

    def test_validate_required_model_credentials_rejects_missing_client_api_key_env(self):
        with patch(
            "main.get_model_config",
            return_value={"client": {}},
        ):
            with pytest.raises(ValueError) as exc_info:
                cli_main.validate_required_model_credentials("missing-api-key-env")

        assert (
            str(exc_info.value)
            == "Model config 'missing-api-key-env' is missing client.api_key_env."
        )

    @pytest.mark.parametrize(
        "config_id",
        [
            "openai-gpt-5-4-2026-03-05",
            "openai-gpt-5-4-2026-03-05-responses",
        ],
    )
    def test_validate_required_model_credentials_rejects_missing_openai_key_for_chat_and_responses_configs(
        self,
        monkeypatch,
        config_id,
    ):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        with pytest.raises(ValueError) as exc_info:
            cli_main.validate_required_model_credentials(config_id)

        assert str(exc_info.value) == (
            "No OPENAI_API_KEY set. "
            f"The selected model config '{config_id}' requires "
            "the OPENAI_API_KEY environment variable to be set in your .env file."
        )

    def test_fetch_available_games_parses_game_ids(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {"game_id": "ls20"},
            {"game_id": "ls21"},
        ]

        mock_session = MagicMock()
        mock_session.get.return_value = mock_response
        mock_session.__enter__.return_value = mock_session
        mock_session.__exit__.return_value = None

        with patch("main.requests.Session", return_value=mock_session):
            games = cli_main.fetch_available_games("https://example.com")

        assert games == ["ls20", "ls21"]
        mock_session.get.assert_called_once_with(
            "https://example.com/api/games",
            timeout=10,
        )

    @pytest.mark.parametrize("config_id", [
        "anthropic-opus-4-7-medium", "anthropic-opus-5-low-provider-adapter",
    ])
    def test_wif_startup_accepts_both_harnesses_without_api_keys(
        self, monkeypatch, anthropic_wif_env, config_id
    ):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY_NO_ZDR", raising=False)
        with patch("benchmarking.runtime_clients.boto3.client") as sts:
            cli_main.validate_required_model_credentials(config_id)
        sts.assert_not_called()

    def test_wif_startup_does_not_require_client_api_key_env(
        self, anthropic_wif_env
    ):
        with patch("main.get_model_config", return_value={
            "runtime": {"sdk": "anthropic-python"}, "client": {},
        }):
            cli_main.validate_required_model_credentials("wif-config")

    def test_wif_startup_rejects_partial_settings_even_with_legacy_key(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FEDERATION_RULE_ID", "fdrl_test")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "legacy-key")

        with pytest.raises(
            ValueError, match="Incomplete Anthropic WIF environment configuration"
        ):
            cli_main.validate_required_model_credentials("anthropic-opus-4-7-medium")

    @pytest.mark.parametrize("config_id", [
        "anthropic-opus-4-7-medium", "anthropic-opus-5-low-provider-adapter",
    ])
    def test_wif_startup_requires_explicit_workspace(
        self, monkeypatch, anthropic_wif_env, config_id
    ):
        monkeypatch.delenv("ANTHROPIC_WORKSPACE_ID")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "legacy-key")

        with pytest.raises(
            ValueError, match="Set non-empty values for: ANTHROPIC_WORKSPACE_ID"
        ):
            cli_main.validate_required_model_credentials(config_id)

    def test_anthropic_legacy_startup_still_requires_api_key(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

        with pytest.raises(ValueError, match="No ANTHROPIC_API_KEY set"):
            cli_main.validate_required_model_credentials("anthropic-opus-4-7-medium")


def _args(*argv: str):
    return cli_main.build_parser().parse_args(list(argv))


@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    """Run main() offline; returns the patched Swarm class."""
    # main() writes logs.log to the cwd and attaches root-logger handlers.
    monkeypatch.chdir(tmp_path)
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", list(root.handlers))
    monkeypatch.setattr(cli_main, "print_requested_resource_lists", lambda *a, **k: False)
    monkeypatch.setattr(cli_main, "validate_required_model_credentials", lambda _id: None)
    monkeypatch.setattr(cli_main, "fetch_available_games", lambda _url: ["ls20-abc"])
    swarm = MagicMock()
    monkeypatch.setattr(cli_main, "Swarm", swarm)
    return swarm


@pytest.mark.unit
class TestSwarmWorkerErrors:
    @pytest.mark.parametrize(
        ("error_type", "exit_code"),
        [
            (cli_main.SwarmPreflightError, 2),
            (ValueError, 1),
            (RuntimeError, 1),
            (cli_main.requests.HTTPError, 1),
        ],
    )
    @pytest.mark.parametrize("cleanup_fails", [False, True])
    @pytest.mark.parametrize("close_fails", [False, True])
    def test_worker_failure_is_logged_and_cleaned_up(
        self,
        monkeypatch,
        tmp_path,
        cli_env,
        error_type,
        exit_code,
        cleanup_fails,
        close_fails,
    ):
        monkeypatch.setattr("sys.argv", ["main.py", "-g", "ls20", "-c", "cfg"])
        monkeypatch.setattr(cli_main.signal, "signal", lambda *_args: None)
        failure = error_type("https://user:worker-secret@host.invalid/?key=token")
        failure.__cause__ = RuntimeError("cause-secret")
        if isinstance(failure, cli_main.requests.HTTPError):
            failure.response = cli_main.requests.Response()
            failure.response.status_code = 429
        cli_env.return_value.main.side_effect = failure
        if close_fails:
            cli_env.return_value.close_scorecard.side_effect = RuntimeError("close-secret")
        if cleanup_fails:
            cleanup_error = RuntimeError("cleanup-secret")
            cleanup_error.__cause__ = RuntimeError("cleanup-cause-secret")
            cli_env.return_value.cleanup.side_effect = cleanup_error
        root = logging.getLogger()
        original_handlers = root.handlers[:]
        original_level = root.level
        try:
            with pytest.raises(SystemExit) as exc_info:
                cli_main.main()
            assert exc_info.value.code == exit_code
            cli_env.return_value.main.assert_called_once()
            cli_env.return_value.request_shutdown.assert_called_once()
            cli_env.return_value.close_scorecard.assert_called_once()
            cli_env.return_value.cleanup.assert_called_once_with(
                None if close_fails else cli_env.return_value.close_scorecard.return_value
            )
            logged = (tmp_path / "logs.log").read_text()
            assert f"Swarm worker failed (exception={error_type.__name__}" in logged
            assert "secret" not in logged
            assert "host.invalid" not in logged
            if isinstance(failure, cli_main.requests.HTTPError):
                assert "http_status=429" in logged
            if cleanup_fails:
                assert "Agent cleanup failed" in logged
            if close_fails:
                assert "Scorecard close failed" in logged
        finally:
            for handler in root.handlers[:]:
                if handler not in original_handlers:
                    root.removeHandler(handler)
                    handler.close()
            root.setLevel(original_level)


@pytest.mark.unit
def test_cleanup_failure_preserves_rehydration_exit_code(monkeypatch, cli_env):
    monkeypatch.setattr("sys.argv", ["main.py", "-g", "ls20", "-c", "cfg"])
    monkeypatch.setattr(cli_main.signal, "signal", lambda *_args: None)
    cli_env.return_value.main.side_effect = RuntimeError("cleanup failed")
    cli_env.return_value.agents = [
        SimpleNamespace(exit_reason=cli_main.ExitReason.REHYDRATION_ERROR)
    ]
    root = logging.getLogger()
    original_handlers = root.handlers[:]
    original_level = root.level
    try:
        with pytest.raises(SystemExit) as exc_info:
            cli_main.main()
        assert exc_info.value.code == cli_main.REHYDRATION_EXIT_CODE == 3
    finally:
        for handler in root.handlers[:]:
            if handler not in original_handlers:
                root.removeHandler(handler)
                handler.close()
        root.setLevel(original_level)


@pytest.mark.unit
class TestRehydrationCli:
    def test_no_rehydrate_returns_nothing(self):
        assert cli_main.resolve_rehydration(_args(), ["g"]) is None

    def test_rehydrate_requires_config(self):
        with pytest.raises(ValueError, match="requires --config"):
            cli_main.resolve_rehydration(_args("--rehydrate", "state=s"), ["g"])

    def test_rehydrate_prepares_inputs(self, monkeypatch):
        prepared = MagicMock()
        calls = {}
        monkeypatch.setattr(cli_main, "parse_rehydrate_args", lambda pairs: ("args", pairs))

        def fake_prepare(args, *, config_id, game_ids):
            calls.update(args=args, config_id=config_id, game_ids=game_ids)
            return prepared

        monkeypatch.setattr(cli_main, "prepare_rehydration", fake_prepare)
        args = _args("-c", "cfg", "--rehydrate", "recording=r", "--rehydrate", "state=s")

        assert cli_main.resolve_rehydration(args, ["ls20-abc"]) is prepared
        assert calls == {
            "args": ("args", ["recording=r", "state=s"]),
            "config_id": "cfg",
            "game_ids": ["ls20-abc"],
        }

    def test_main_exits_with_rehydration_code_on_invalid_inputs(
        self, monkeypatch, cli_env
    ):
        monkeypatch.setattr(
            "sys.argv",
            ["main.py", "-g", "ls20", "-c", "cfg", "--rehydrate", "state=missing.json"],
        )

        with pytest.raises(SystemExit) as excinfo:
            cli_main.main()

        assert excinfo.value.code == cli_main.REHYDRATION_EXIT_CODE == 3
        cli_env.assert_not_called()


@pytest.fixture
def shutdown_state(monkeypatch, caplog):
    """Reset the shutdown globals and restore signal handlers after the test."""
    monkeypatch.setattr(cli_main, "_shutting_down", False)
    monkeypatch.setattr(cli_main, "_swarm", None)
    caplog.set_level(logging.INFO)
    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)


def _messages(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records]


@pytest.mark.unit
@pytest.mark.usefixtures("shutdown_state")
class TestShutdownSignals:
    @pytest.mark.parametrize(
        ("signum", "code"), [(signal.SIGINT, 130), (signal.SIGTERM, 143)]
    )
    def test_exit_code_without_swarm(self, caplog, signum, code):
        with pytest.raises(SystemExit) as excinfo:
            cli_main.handle_shutdown_signal(signum, None)

        assert excinfo.value.code == code
        assert "SHUTDOWN: no scorecard opened" in _messages(caplog)

    @pytest.mark.parametrize(
        ("signum", "code"), [(signal.SIGINT, 130), (signal.SIGTERM, 143)]
    )
    @pytest.mark.parametrize("close_fails", [False, True])
    def test_signal_preserves_exit_code_despite_recovery_failures(
        self, monkeypatch, caplog, signum, code, close_fails
    ):
        swarm = MagicMock()
        swarm.cleanup.side_effect = RuntimeError("cleanup-secret")
        swarm.close_scorecard.return_value.model_dump.return_value = {}
        swarm.card_id = "card-123"
        if close_fails:
            swarm.close_scorecard.side_effect = RuntimeError("close-secret")
        monkeypatch.setattr(cli_main, "_swarm", swarm)
        with pytest.raises(SystemExit) as exc_info:
            cli_main.handle_shutdown_signal(signum, None)
        assert exc_info.value.code == code
        swarm.cleanup.assert_called_once_with(
            None if close_fails else swarm.close_scorecard.return_value
        )
        assert "Agent cleanup failed" in caplog.text
        assert "secret" not in caplog.text

    @pytest.mark.parametrize("stalled_step", ["close_scorecard", "cleanup"])
    def test_signal_recovery_has_a_deadline(self, monkeypatch, caplog, stalled_step):
        swarm = MagicMock()
        swarm.close_scorecard.return_value = None
        release = threading.Event()
        finished = threading.Event()

        def stalled_callback(*_args):
            try:
                assert release.wait(3)
            finally:
                finished.set()

        getattr(swarm, stalled_step).side_effect = stalled_callback
        monkeypatch.setattr(cli_main, "_swarm", swarm)
        monkeypatch.setattr(cli_main, "SHUTDOWN_BUDGET_SECONDS", 0.02)
        try:
            with pytest.raises(SystemExit) as exc_info:
                cli_main.handle_shutdown_signal(signal.SIGTERM, None)
            assert exc_info.value.code == 143
            assert not finished.is_set()
            if stalled_step == "close_scorecard":
                assert "Scorecard close deadline exceeded" in caplog.text
                swarm.cleanup.assert_called_once_with(None)
            else:
                assert "Shutdown recovery exceeded" in caplog.text
        finally:
            release.set()
            assert finished.wait(1)

    def test_shutdown_applies_a_late_scorecard_after_local_cleanup(self, monkeypatch):
        swarm = MagicMock()
        release_close = threading.Event()
        scorecard = Mock()

        def close_remote():
            assert release_close.wait(2)
            return scorecard

        def cleanup_local(card):
            if card is None:
                release_close.set()

        swarm.close_scorecard.side_effect = close_remote
        swarm.cleanup.side_effect = cleanup_local
        monkeypatch.setattr(cli_main, "SHUTDOWN_BUDGET_SECONDS", 0.2)
        assert cli_main.finish_swarm_for_shutdown(swarm) is scorecard
        assert [call.args[0] for call in swarm.cleanup.call_args_list] == [None, scorecard]

    def test_close_result_is_read_after_thread_completion(self, monkeypatch):
        class CompletingThread:
            def __init__(self, target, **_kwargs):
                self.target = target
                self.finished = False

            def start(self):
                pass

            def join(self, timeout):
                pass

            def is_alive(self):
                if not self.finished:
                    self.target()
                    self.finished = True
                return False

        swarm = MagicMock()
        monkeypatch.setattr(cli_main.threading, "Thread", CompletingThread)
        scorecard = cli_main.finish_swarm_for_shutdown(swarm)
        assert scorecard is swarm.close_scorecard.return_value
        swarm.cleanup.assert_called_once_with(scorecard)

    def test_nested_signal_during_close_is_ignored(self, caplog, monkeypatch):
        swarm = MagicMock()
        swarm.card_id = "card-123"
        swarm.close_scorecard.side_effect = (
            lambda: cli_main.handle_shutdown_signal(signal.SIGINT, None)
        )
        monkeypatch.setattr(cli_main, "_swarm", swarm)

        with pytest.raises(SystemExit) as excinfo:
            cli_main.handle_shutdown_signal(signal.SIGTERM, None)

        assert excinfo.value.code == 143
        swarm.request_shutdown.assert_called_once()
        swarm.close_scorecard.assert_called_once()
        assert "Ignoring SIGINT: shutdown already in progress." in _messages(caplog)

    def test_signal_during_startup_exits_before_swarm(self, caplog, monkeypatch, cli_env):
        monkeypatch.setattr("sys.argv", ["main.py", "-g", "ls20", "-c", "cfg"])

        def fetch_games(_url):
            signal.raise_signal(signal.SIGTERM)
            return ["ls20-abc"]

        monkeypatch.setattr(cli_main, "fetch_available_games", fetch_games)

        with pytest.raises(SystemExit) as excinfo:
            cli_main.main()

        assert excinfo.value.code == 143
        cli_env.assert_not_called()
        assert "SHUTDOWN: no scorecard opened" in _messages(caplog)
