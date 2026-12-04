"""Verify keepalive through real SDK sockets for both Gemini harness paths."""

import base64
import builtins
import datetime
import errno
import ipaddress
import json
import logging
import os
import select
import shutil
import socket
import ssl
import subprocess
import threading
import time
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpcore
import httpcore._backends.sync as sync_backend
import httpx
import httpx._utils as httpx_utils
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from google import genai

from benchmarking import google_http, runtime_clients
from benchmarking.runtime_adapters import build_model_runtime_adapter
from benchmarking.runtime_models import Message, ModelRequest
from benchmarking.runtime_registry import build_stateful_runtime_adapter
from benchmarking.runtime_state import ModelTurnRequest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("entrypoint", ["arguments", "factory"])
def test_direct_client_bypass_errors_do_not_expose_port_tokens(monkeypatch, entrypoint):
    monkeypatch.setattr(
        httpx_utils,
        "getproxies",
        lambda: {
            "no": "https://example.invalid:proxy-secret",
        },
    )
    monkeypatch.setenv("TEST_GOOGLE_KEY", "test-key")

    def unexpected_client(*_args, **_kwargs):
        pytest.fail("Invalid bypass settings must fail before SDK client construction")

    monkeypatch.setattr(runtime_clients.google_genai, "Client", unexpected_client)
    with pytest.raises(ValueError, match="NO_PROXY") as exc_info:
        if entrypoint == "arguments":
            google_http.google_http_client_args()
        else:
            runtime_clients.build_model_runtime_client(
                runtime_config={"sdk": "google-genai"},
                client_config={"api_key_env": "TEST_GOOGLE_KEY"},
                config_id="test-config",
            )
    assert "proxy-secret" not in "".join(traceback.format_exception(exc_info.value))


@pytest.mark.parametrize("active_proxy", [False, True])
@pytest.mark.parametrize(
    "bypass",
    [
        "https://",
        "all://",
        "https://:443",
        "https://example.invalid/",
        "https://example.invalid/private",
        "https://example.invalid?query",
        "https://example.invalid#fragment",
        "https://user:password@example.invalid",
        "example.invalid/path",
        "10.0.0.0/8",
        "https://example.invalid:0",
        "https://example.invalid:65536",
    ],
)
def test_shared_bypass_settings_keep_httpx_routing(monkeypatch, active_proxy, bypass):
    proxies = {"no": bypass}
    if active_proxy:
        proxies["https"] = "http://proxy.invalid:8080"
    monkeypatch.setattr(httpx_utils, "getproxies", lambda: proxies)
    urls = [
        httpx.URL(value)
        for value in (
            "https://generativelanguage.googleapis.com",
            "https://example.invalid/other",
            "https://10.0.0.0",
            "https://10.1.2.3",
            "http://example.invalid",
        )
    ]
    with httpx.Client() as reference:
        expected = [
            isinstance(reference._transport_for_url(url)._pool, httpcore.HTTPProxy)
            for url in urls
        ]
    google_http.validate_google_client_settings()
    with httpx.Client(**google_http.google_http_client_args()) as tuned:
        actual = [
            isinstance(tuned._transport_for_url(url)._pool, httpcore.HTTPProxy)
            for url in urls
        ]
    assert actual == expected


@pytest.mark.parametrize("active_proxy", [False, True])
def test_proxy_bypass_root_slash_matches_host(monkeypatch, active_proxy):
    proxies = {"no": "https://example.invalid/"}
    if active_proxy:
        proxies["https"] = "http://proxy.invalid:8080"
    monkeypatch.setattr(httpx_utils, "getproxies", lambda: proxies)
    google_http.validate_google_client_settings()
    with httpx.Client(**google_http.google_http_client_args()) as client:
        routes = [
            client._transport_for_url(httpx.URL(url))
            for url in ("https://example.invalid/", "https://example.invalid/other")
        ]
        assert isinstance(routes[0], google_http._KeepaliveTransport)
        assert routes[0] is routes[1]


def test_client_setup_leaves_proxy_transport_construction_to_sdk(monkeypatch):
    monkeypatch.setattr(
        httpx_utils,
        "getproxies",
        lambda: {
            "https": "https://proxy.invalid:8080",
            "no": "example.invalid",
        },
    )

    def unexpected_transport(*_args, **_kwargs):
        pytest.fail("Client arguments must not construct throwaway proxy transports")

    monkeypatch.setattr(httpx, "HTTPTransport", unexpected_transport)
    args = google_http.google_http_client_args()
    for transport in set(args["mounts"].values()):
        transport.close()


def test_proxy_bypass_wildcard_keeps_direct_transport(monkeypatch):
    monkeypatch.setattr(
        httpx_utils,
        "getproxies",
        lambda: {
            "https": "http://proxy.invalid:8080",
            "no": "*",
        },
    )
    args = google_http.google_http_client_args()
    with httpx.Client(**args) as client:
        for url in ("http://example.invalid", "https://example.invalid"):
            assert client._transport_for_url(httpx.URL(url)) is args["transport"]


@pytest.mark.parametrize("port", [1, 65535])
def test_valid_proxy_port_boundaries_are_checked_without_connecting(monkeypatch, port):
    monkeypatch.setattr(
        httpx_utils,
        "getproxies",
        lambda: {
            "https": f"http://proxy.invalid:{port}",
        },
    )

    def unexpected_connection(*_args, **_kwargs):
        pytest.fail("Preflight must not open network connections")

    monkeypatch.setattr(socket, "create_connection", unexpected_connection)
    google_http.validate_google_client_settings()


def test_missing_socks_support_names_setting_without_url(monkeypatch):
    monkeypatch.setattr(
        httpx_utils,
        "getproxies",
        lambda: {
            "https": "socks5://username:proxy-secret@proxy.invalid:1080",
        },
    )
    original_import = builtins.__import__

    def missing_socks(name, *args, **kwargs):
        if name == "socksio":
            raise ImportError("SOCKS support unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_socks)
    with pytest.raises(ValueError, match="HTTPS_PROXY.*socksio") as exc_info:
        google_http.validate_google_client_settings()
    assert "proxy-secret" not in str(exc_info.value)


@pytest.mark.parametrize("active_proxy", [False, True])
@pytest.mark.parametrize(
    "value",
    [
        "https://proxy-secret@proxy.invalid:bad-port",
        "https://[invalid-address]",
    ],
)
def test_invalid_proxy_bypass_fails_without_exposing_its_value(
    monkeypatch, active_proxy, value
):
    proxies = {"no": value}
    if active_proxy:
        proxies["https"] = "http://proxy.invalid:8080"
    monkeypatch.setattr(httpx_utils, "getproxies", lambda: proxies)
    with pytest.raises(ValueError, match="NO_PROXY") as exc_info:
        google_http.validate_google_client_settings()
    assert value not in str(exc_info.value)
    assert "proxy-secret" not in str(exc_info.value)
    assert exc_info.value.__suppress_context__


@pytest.mark.parametrize(
    "value",
    [
        "ftp://username:proxy-secret@proxy.invalid:8080",
        "http://username:proxy-secret@proxy.invalid:bad-port",
        "http://username:proxy-secret@proxy.invalid:0",
        "http://username:proxy-secret@proxy.invalid:-1",
        "http://username:proxy-secret@proxy.invalid:65536",
        "http://",
    ],
)
def test_invalid_proxy_fails_without_exposing_its_value(monkeypatch, value):
    monkeypatch.setattr(httpx_utils, "getproxies", lambda: {"https": value})
    with pytest.raises(ValueError, match="HTTPS_PROXY") as exc_info:
        google_http.validate_google_client_settings()
    assert value not in str(exc_info.value)
    assert "proxy-secret" not in str(exc_info.value)
    assert exc_info.value.__suppress_context__


@pytest.mark.parametrize("invalid_kind", ["missing", "file", "unreadable"])
def test_invalid_ca_directory_fails_at_client_setup(
    monkeypatch, tmp_path, invalid_kind
):
    directory = tmp_path / "ca"
    if invalid_kind == "file":
        directory.write_text("not a directory")
    elif invalid_kind == "unreadable":
        directory.mkdir()
        monkeypatch.setattr(os, "access", lambda *_args: False)
    monkeypatch.setenv("SSL_CERT_DIR", str(directory))
    with pytest.raises(ValueError, match="SSL_CERT_DIR"):
        google_http.google_http_client_args()


def test_ca_directory_path_list_is_validated_and_preserved(monkeypatch, tmp_path):
    directories = [tmp_path / "one", tmp_path / "two"]
    for directory in directories:
        directory.mkdir()
    value = os.pathsep.join(str(directory) for directory in directories)
    monkeypatch.setenv("SSL_CERT_DIR", value)
    monkeypatch.setattr(httpx_utils, "getproxies", dict)
    context_paths = []
    create_context = ssl.create_default_context

    def capture_context(*args, **kwargs):
        context_paths.append(kwargs.get("capath"))
        return create_context(*args, **kwargs)

    monkeypatch.setattr(ssl, "create_default_context", capture_context)
    with httpx.Client(**google_http.google_http_client_args()):
        pass
    assert context_paths == [value]


@pytest.mark.parametrize("error_number", [errno.EBADF, errno.EIO])
def test_broken_socket_fails_before_tls_or_request_write(monkeypatch, error_number):
    connections = []
    closed = []

    class BrokenSocket:
        family = socket.AF_INET

        def setsockopt(self, *_args):
            raise OSError(error_number, "Broken socket")

    class BrokenStream(httpcore.NetworkStream):
        def get_extra_info(self, _name):
            return BrokenSocket()

        def start_tls(self, *_args, **_kwargs):
            pytest.fail("TLS must not start on a broken socket")

        def write(self, *_args, **_kwargs):
            pytest.fail("Request must not be written to a broken socket")

        def close(self):
            closed.append(True)

    def connect_tcp(*_args, **_kwargs):
        connections.append(True)
        return BrokenStream()

    monkeypatch.setattr(sync_backend.SyncBackend, "connect_tcp", connect_tcp)
    with httpx.Client(
        transport=google_http._KeepaliveTransport(
            ((socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),), ssl.create_default_context()
        )
    ) as client:
        with pytest.raises(httpx.ConnectError, match=f"errno={error_number}"):
            client.post("https://gemini.invalid", content=b"prompt")
    assert len(connections) == 1
    assert len(closed) == 1


def test_live_settings_log_socket_family_and_applied_values(monkeypatch, caplog):
    class ConnectedSocket:
        family = socket.AF_INET6

        def setsockopt(self, *_args):
            pass

    stream = SimpleNamespace(get_extra_info=lambda _name: ConnectedSocket())
    monkeypatch.setattr(sync_backend.SyncBackend, "connect_tcp", lambda *_args: stream)
    options = google_http._keepalive_socket_options()
    with caplog.at_level(logging.INFO, logger=google_http.__name__):
        google_http._KeepaliveBackend().connect_tcp(
            "test.invalid", 443, socket_options=options
        )
    assert f"family={socket.AF_INET6}" in caplog.text
    for option in options:
        assert repr(option) in caplog.text


def test_connected_ipv6_socket_tries_settings_rejected_by_ipv4(monkeypatch):
    sockets = []
    options = google_http._keepalive_socket_options()

    class ConnectedSocket:
        def __init__(self, family):
            self.family = family
            self.attempted = []

        def setsockopt(self, *option):
            self.attempted.append(option)
            if self.family == socket.AF_INET and option[0] == socket.IPPROTO_TCP:
                raise OSError(errno.ENOPROTOOPT, "Unavailable for IPv4")

    def connect_tcp(_self, host, *_args):
        sock = ConnectedSocket(socket.AF_INET if host == "ipv4" else socket.AF_INET6)
        sockets.append(sock)
        return SimpleNamespace(get_extra_info=lambda _name: sock)

    monkeypatch.setattr(sync_backend.SyncBackend, "connect_tcp", connect_tcp)
    backend = google_http._KeepaliveBackend()
    for host in ("ipv4", "ipv6"):
        backend.connect_tcp(host, 443, socket_options=options)
    assert sockets[0].attempted == list(options)
    assert sockets[1].attempted == list(options)


def test_direct_proxy_bypass_routes_share_one_connection_pool(monkeypatch):
    monkeypatch.setattr(
        httpx_utils,
        "getproxies",
        lambda: {"http": "http://proxy.invalid:8080", "no": "one.invalid,two.invalid"},
    )
    with httpx.Client(**google_http.google_http_client_args()) as client:
        routes = [
            client._transport_for_url(httpx.URL(url))
            for url in (
                "http://one.invalid",
                "http://two.invalid",
                "https://other.invalid",
            )
        ]
        assert all(route is routes[0] for route in routes)
        assert (
            client._transport_for_url(httpx.URL("http://other.invalid"))
            is not routes[0]
        )


def test_tuned_pool_retains_httpx_default_connection_limits():
    with (
        httpx.HTTPTransport() as reference,
        google_http._KeepaliveTransport(
            ((socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),),
            ssl.create_default_context(),
        ) as tuned,
    ):
        for attribute in (
            "_max_connections",
            "_max_keepalive_connections",
            "_keepalive_expiry",
        ):
            assert getattr(tuned._pool, attribute) == getattr(
                reference._pool, attribute
            )


@pytest.fixture(scope="module")
def https_certificate(tmp_path_factory):
    directory = tmp_path_factory.mktemp("gemini-https")
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    cert_path = directory / "ca.pem"
    key_path = directory / "server-key.pem"
    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    ca_dir = None
    if openssl := shutil.which("openssl"):
        result = subprocess.run(
            [openssl, "x509", "-hash", "-noout", "-in", str(cert_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        ca_hash = result.stdout.strip()
        assert len(ca_hash) == 8 and all(c in "0123456789abcdef" for c in ca_hash)
        ca_dir = directory / "certs"
        ca_dir.mkdir()
        shutil.copyfile(cert_path, ca_dir / f"{ca_hash}.0")
    return cert_path, key_path, ca_dir


@pytest.mark.parametrize("routing", ["direct", "bypass", "proxy"])
@pytest.mark.parametrize("reject_options", [False, True])
@pytest.mark.parametrize("ca_source", ["file", "directory"])
def test_sdk_https_preserves_custom_ca_and_socket_error_fallback(
    monkeypatch, https_certificate, routing, reject_options, ca_source
):
    cert_path, key_path, ca_dir = https_certificate
    if ca_source == "directory":
        if ca_dir is None:
            pytest.skip("openssl is required to create a hashed CA directory")
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
        monkeypatch.setenv("SSL_CERT_DIR", str(ca_dir))
    else:
        monkeypatch.setenv("SSL_CERT_FILE", str(cert_path))
        monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    proxies = (
        {"https": "http://proxy.invalid:8080", "no": "127.0.0.1"}
        if routing == "bypass"
        else {}
    )
    monkeypatch.setattr(httpx_utils, "getproxies", lambda: proxies)
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            requests.append(self.path)
            payload = json.dumps(
                {
                    "candidates": [
                        {
                            "content": {"parts": [{"text": "ACTION1"}]},
                            "finishReason": "STOP",
                        }
                    ]
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert_path, key_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.socket = tls.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    proxy_server = None
    proxy_thread = None
    proxy_connections = []
    try:
        if routing == "proxy":

            class ConnectProxy(BaseHTTPRequestHandler):
                def do_CONNECT(self):
                    assert self.path == f"127.0.0.1:{server.server_port}"
                    proxy_connections.append(self.path)
                    self.close_connection = True
                    self.connection.settimeout(5)
                    with socket.create_connection(
                        server.server_address, timeout=5
                    ) as upstream:
                        self.send_response(200)
                        self.end_headers()
                        deadline = time.monotonic() + 10
                        while time.monotonic() < deadline:
                            ready, _, _ = select.select(
                                [self.connection, upstream], [], [], 0.1
                            )
                            for source in ready:
                                try:
                                    data = source.recv(65536)
                                    if not data:
                                        return
                                    target = (
                                        upstream
                                        if source is self.connection
                                        else self.connection
                                    )
                                    target.sendall(data)
                                except OSError:
                                    return

                def log_message(self, *_args):
                    pass

            proxy_server = ThreadingHTTPServer(("127.0.0.1", 0), ConnectProxy)
            proxy_thread = threading.Thread(
                target=proxy_server.serve_forever,
                kwargs={"poll_interval": 0.01},
                daemon=True,
            )
            proxy_thread.start()
            proxies["https"] = f"http://127.0.0.1:{proxy_server.server_port}"
        if reject_options:
            original_socket = socket.socket

            class RejectOptionsSocket(original_socket):
                def setsockopt(self, level, option, value):
                    if (level, option) == (socket.SOL_SOCKET, socket.SO_KEEPALIVE):
                        try:
                            self.getpeername()
                        except OSError:
                            pass
                        else:
                            raise OSError(errno.EACCES, "Denied on connected socket")
                    return super().setsockopt(level, option, value)

            monkeypatch.setattr(socket, "socket", RejectOptionsSocket)
        args = google_http.google_http_client_args()
        assert args["verify"].verify_mode == ssl.CERT_REQUIRED
        transports = (
            [args["transport"]]
            if "transport" in args
            else list(args["mounts"].values())
        )
        assert transports and all(
            t._pool._ssl_context is args["verify"] for t in transports
        )
        with genai.Client(
            api_key="test-key",
            http_options={
                "base_url": f"https://127.0.0.1:{server.server_port}",
                "client_args": args,
                "timeout": 5000,
            },
        ) as client:
            response = client.models.generate_content(
                model="test-model", contents="frame"
            )
            assert response.text == "ACTION1"
            assert len(requests) == 1
            assert len(proxy_connections) == (1 if routing == "proxy" else 0)
    finally:
        if proxy_server is not None:
            if proxy_thread is not None and proxy_thread.is_alive():
                proxy_server.shutdown()
            proxy_server.server_close()
            if proxy_thread is not None and proxy_thread.ident is not None:
                proxy_thread.join(timeout=5)
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize(
    "core_error,expected_error",
    [
        (httpcore.ConnectError, httpx.ConnectError),
        (httpcore.ReadError, httpx.ReadError),
        (httpcore.WriteError, httpx.WriteError),
        (httpcore.ReadTimeout, httpx.ReadTimeout),
    ],
)
def test_transport_does_not_retry_network_or_post_connect_errors(
    monkeypatch, core_error, expected_error
):
    connections = []
    request_starts = []

    class FailedStream(httpcore.NetworkStream):
        def start_tls(self, *_args, **_kwargs):
            return self

        def write(self, buffer, timeout=None):
            if buffer.startswith(b"POST "):
                request_starts.append(True)
            if core_error is httpcore.WriteError:
                raise core_error("Request write failed")

        def read(self, max_bytes, timeout=None):
            raise core_error("Response read failed")

        def close(self):
            pass

    def connect_tcp(*_args, **_kwargs):
        connections.append(True)
        if core_error is httpcore.ConnectError:
            raise core_error("Connection failed") from OSError(
                errno.ECONNREFUSED, "Unavailable"
            )
        return FailedStream()

    monkeypatch.setattr(google_http._KeepaliveBackend, "connect_tcp", connect_tcp)
    transport = google_http._KeepaliveTransport(
        ((socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),), ssl.create_default_context()
    )
    with httpx.Client(transport=transport) as client:
        with pytest.raises(expected_error):
            client.post("https://gemini.invalid", content=b"prompt")
    assert len(connections) == 1
    assert len(request_starts) == (0 if core_error is httpcore.ConnectError else 1)


@pytest.mark.parametrize(
    "error_number,winerror",
    [
        (errno.ENOPROTOOPT, None),
        (errno.EACCES, None),
        (errno.EPERM, None),
        (10013, None),
        (10022, None),
        (10042, None),
        (10045, None),
        (errno.EIO, 10042),
    ],
)
def test_live_socket_failures_are_logged_to_disk_once(
    monkeypatch, tmp_path, error_number, winerror
):
    class ConnectedSocket:
        family = socket.AF_INET

        def setsockopt(self, *_args):
            exc = OSError(error_number, "Unavailable")
            if winerror is not None:
                exc.winerror = winerror
            raise exc

    sock = ConnectedSocket()
    stream = SimpleNamespace(get_extra_info=lambda _name: sock)
    monkeypatch.setattr(sync_backend.SyncBackend, "connect_tcp", lambda *_args: stream)
    path = tmp_path / "logs.log"
    handler = logging.FileHandler(path)
    google_http.logger.addHandler(handler)
    try:
        backend = google_http._KeepaliveBackend()
        for family in (socket.AF_INET, socket.AF_INET6):
            sock.family = family
            for _ in range(2):
                assert (
                    backend.connect_tcp(
                        "test.invalid",
                        443,
                        socket_options=google_http._keepalive_socket_options(),
                    )
                    is stream
                )
    finally:
        google_http.logger.removeHandler(handler)
        handler.close()
    logged = path.read_text()
    assert logged.count(f"errno={winerror or error_number}") == 2
    for family in (socket.AF_INET, socket.AF_INET6):
        assert f"family={family}" in logged
    assert f"option={(socket.SOL_SOCKET, socket.SO_KEEPALIVE)}" in logged


@pytest.mark.parametrize(
    "proxies,url,proxied",
    [
        ({"http": "http://proxy.invalid:8080"}, "https://gemini.invalid", False),
        ({"http": "http://proxy.invalid:8080"}, "http://gemini.invalid", True),
        ({"https": "http://proxy.invalid:8080"}, "http://gemini.invalid", False),
        ({"https": "http://proxy.invalid:8080"}, "https://gemini.invalid", True),
        ({"all": "http://proxy.invalid:8080"}, "https://gemini.invalid", True),
        ({"all": "http://proxy.invalid:8080"}, "http://gemini.invalid", True),
        (
            {"https": "http://proxy.invalid:8080", "no": "gemini.invalid"},
            "https://gemini.invalid",
            False,
        ),
        (
            {"all": "http://proxy.invalid:8080", "no": "gemini.invalid"},
            "https://gemini.invalid",
            False,
        ),
        (
            {"all": "http://proxy.invalid:8080", "no": "gemini.invalid"},
            "https://other.invalid",
            True,
        ),
        (
            {"https": "http://proxy.invalid:8080", "no": "*"},
            "https://gemini.invalid",
            False,
        ),
    ],
)
def test_proxy_routing_keeps_all_direct_connections_alive(
    monkeypatch, proxies, url, proxied
):
    monkeypatch.setattr(httpx_utils, "getproxies", lambda: proxies)
    options = ((socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),)
    monkeypatch.setattr(google_http, "_keepalive_socket_options", lambda: options)
    with httpx.Client(**google_http.google_http_client_args()) as client:
        transport = client._transport_for_url(httpx.URL(url))
        assert isinstance(transport._pool, httpcore.HTTPProxy) is proxied
        if not proxied:
            assert transport._pool._socket_options == options


@pytest.fixture(autouse=True)
def clear_keepalive_cache(monkeypatch):
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    cached_functions = (
        google_http._keepalive_socket_options,
        google_http._log_live_option_failure,
        google_http._log_live_settings,
    )
    for function in cached_functions:
        function.cache_clear()
    yield
    for function in cached_functions:
        function.cache_clear()


@pytest.mark.parametrize("idle_name", ["TCP_KEEPIDLE", "TCP_KEEPALIVE", None])
def test_keepalive_options_support_platform_socket_constants(monkeypatch, idle_name):
    constants = {
        "SOL_SOCKET": 1,
        "SO_KEEPALIVE": 2,
        "IPPROTO_TCP": 3,
    }
    expected = [(1, 2, 1)]
    if idle_name:
        constants.update({idle_name: 6, "TCP_KEEPINTVL": 7, "TCP_KEEPCNT": 8})
        expected += [(3, 6, 60), (3, 7, 15), (3, 8, 4)]
    monkeypatch.setattr(google_http, "socket", SimpleNamespace(**constants))

    assert google_http._keepalive_socket_options() == tuple(expected)


@pytest.mark.parametrize(
    "state,stream,routing,reject_live_options",
    [
        ("manual_rolling", False, "direct", None),
        ("manual_rolling", True, "direct", None),
        ("continuous_conversation", False, "direct", None),
        ("continuous_conversation", True, "direct", None),
        ("manual_rolling", True, "proxy", None),
        ("continuous_conversation", True, "bypass", "tuning"),
    ],
)
def test_harness_requests_apply_keepalive_and_preserve_routing(
    monkeypatch, state, stream, routing, reject_live_options, caplog
):
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        httpx_utils, "getproxies", urllib.request.getproxies_environment
    )
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("TEST_GOOGLE_KEY", "test-key")
    use_proxy = routing == "proxy"
    candidate_options = google_http._keepalive_socket_options()
    if not candidate_options:
        pytest.skip("TCP keepalive is unavailable on this platform")
    rejected_option = (socket.SOL_SOCKET, socket.SO_KEEPALIVE)
    if reject_live_options == "tuning":
        if len(candidate_options) < 2:
            pytest.skip("No optional tuning settings supported on this platform")
        rejected_option = candidate_options[1][:2]
    # Establish expected support independently of the transport under test,
    # using the same address family and a connected local socket.
    supported_options = {}
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        with socket.create_connection(listener.getsockname()) as probe:
            peer, _ = listener.accept()
            with peer:
                for level, option, value in candidate_options:
                    try:
                        probe.setsockopt(level, option, value)
                        supported_options[(level, option)] = probe.getsockopt(
                            level, option
                        )
                    except OSError:
                        pass
    if (socket.SOL_SOCKET, socket.SO_KEEPALIVE) not in supported_options:
        pytest.skip("The OS does not support TCP keepalive on this socket")
    connect = sync_backend.SyncBackend.connect_tcp
    tuned_connect = google_http._KeepaliveBackend.connect_tcp
    sockets = []
    requests = []

    def record_socket(connection):
        sock = connection.get_extra_info("socket")
        settings = {}
        for level, option, _ in candidate_options:
            try:
                settings[(level, option)] = sock.getsockopt(level, option)
            except OSError:
                pass
        sockets.append(settings)
        return connection

    def inspect_socket(self, *args, **kwargs):
        connection = connect(self, *args, **kwargs)
        return (
            connection
            if isinstance(self, google_http._KeepaliveBackend)
            else record_socket(connection)
        )

    def inspect_tuned_socket(self, *args, **kwargs):
        return record_socket(tuned_connect(self, *args, **kwargs))

    monkeypatch.setattr(sync_backend.SyncBackend, "connect_tcp", inspect_socket)
    monkeypatch.setattr(
        google_http._KeepaliveBackend, "connect_tcp", inspect_tuned_socket
    )
    signature = base64.b64encode(b"test-signature").decode()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append(
                (self.path, self.headers.get("X-Server-Timeout"), json.loads(body))
            )
            response = {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "text": "plan",
                                    "thought": True,
                                    "thoughtSignature": signature,
                                },
                                {"text": f"ACTION{len(requests)}"},
                            ],
                        },
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 2,
                    "candidatesTokenCount": 1,
                    "thoughtsTokenCount": 1,
                    "totalTokenCount": 4,
                },
            }
            payload = json.dumps(response)
            content_type = "application/json"
            if stream:
                payload = f"data: {payload}\n\n"
                content_type = "text/event-stream"
            data = payload.encode()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    if reject_live_options:
        original_socket = socket.socket

        class RejectLiveOptionsSocket(original_socket):
            def setsockopt(self, level, option, value):
                if (level, option) == rejected_option:
                    try:
                        self.getpeername()
                    except OSError:
                        pass
                    else:
                        raise OSError(
                            errno.ENOPROTOOPT
                            if reject_live_options == "tuning"
                            else reject_live_options,
                            "Unsupported on live socket",
                        )
                return super().setsockopt(level, option, value)

        monkeypatch.setattr(socket, "socket", RejectLiveOptionsSocket)
    if routing != "direct":
        proxy = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setenv("HTTP_PROXY", proxy)
        monkeypatch.setenv(
            "NO_PROXY",
            "" if use_proxy else ("*" if routing == "bypass-all" else "127.0.0.1"),
        )
    real_client = genai.Client
    clients = []

    def create_client(**kwargs):
        kwargs["http_options"].base_url = (
            "http://gemini.invalid"
            if use_proxy
            else f"http://127.0.0.1:{server.server_port}"
        )
        client = real_client(**kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(runtime_clients.google_genai, "Client", create_client)
    runtime_config = {"sdk": "google-genai", "api": "generate_content", "state": state}
    request_config = {
        "model": "models/test-model",
        "stream": stream,
        "max_output_tokens": 100,
        "thinking_config": {"include_thoughts": True},
        "http_options": {"timeout": 10000},
    }
    try:
        client = runtime_clients.build_model_runtime_client(
            runtime_config=runtime_config,
            client_config={"api_key_env": "TEST_GOOGLE_KEY"},
            config_id="test-gemini",
        )
        model = build_model_runtime_adapter(
            client=client,
            runtime_config=runtime_config,
            config_id="test-gemini",
        )
        if state == "continuous_conversation":
            adapter = build_stateful_runtime_adapter(
                model_adapter=model,
                runtime_config=runtime_config,
                config_id="test-gemini",
            )
            previous = adapter.initial_state()
            for index in range(2):
                turn = adapter.invoke_turn(
                    ModelTurnRequest(
                        system_prompt="system",
                        new_messages=[Message(role="user", content="frame")],
                        request_config=request_config,
                        previous_state=previous,
                    )
                )
                assert turn.response.output_text == f"ACTION{index + 1}"
                assert turn.response.usage.reasoning_tokens == 1
                previous = turn.state
            replay = requests[1][2]["contents"][1]
            assert replay["role"] == "model"
            assert replay["parts"][0]["thoughtSignature"] == signature
        else:
            for index in range(2):
                response = model.invoke(
                    ModelRequest(
                        messages=[Message(role="user", content="frame")],
                        request_config=request_config,
                    )
                )
                assert response.output_text == f"ACTION{index + 1}"
                assert response.usage.reasoning_tokens == 1
        assert len(sockets) == 1
        for settings in sockets:
            keepalive = (socket.SOL_SOCKET, socket.SO_KEEPALIVE)
            assert bool(settings[keepalive]) is (
                not use_proxy
                and (not reject_live_options or reject_live_options == "tuning")
            )
            if not use_proxy and (
                not reject_live_options or reject_live_options == "tuning"
            ):
                for key, expected in supported_options.items():
                    if reject_live_options == "tuning" and key == rejected_option:
                        continue
                    actual = settings[key]
                    if key == keepalive:
                        assert bool(actual) is bool(expected)
                    else:
                        assert actual == expected
        assert len(requests) == 2
        if reject_live_options and not use_proxy:
            error_number = (
                errno.ENOPROTOOPT
                if reject_live_options == "tuning"
                else reject_live_options
            )
            assert (
                caplog.text.count(f"option={rejected_option} errno={error_number}") == 1
            )
        elif use_proxy:
            assert "Gemini live socket option rejected" not in caplog.text
        for path, server_timeout, body in requests:
            assert path.startswith(
                "http://gemini.invalid/v1beta/" if use_proxy else "/v1beta/"
            )
            assert ("streamGenerateContent" in path) is stream
            assert server_timeout == "10"
            assert body["generationConfig"]["maxOutputTokens"] == 100
            assert "socket_options" not in json.dumps(body)
    finally:
        for client in clients:
            client.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
