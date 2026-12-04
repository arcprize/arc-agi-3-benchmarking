"""HTTP transport settings for long-running Gemini requests."""

from __future__ import annotations

import errno
import logging
import os
import socket
import ssl
from collections.abc import Iterable
from contextlib import ExitStack
from functools import lru_cache
from typing import Any
from urllib.parse import urlsplit

import certifi
import httpcore
import httpx
from httpx._utils import get_environment_proxies

logger = logging.getLogger(__name__)


def reset_diagnostics() -> None:
    """Start a new CLI run's diagnostics after its log handlers are attached."""
    _keepalive_socket_options.cache_clear()
    _log_live_option_failure.cache_clear()
    _log_live_settings.cache_clear()


@lru_cache(maxsize=128)
def _log_live_option_failure(
    family: int, option: tuple[int, int], error_number: int | None
) -> None:
    logger.warning(
        "Gemini live socket option rejected: family=%s option=%s errno=%s; "
        "retaining accepted settings without retrying the request.",
        family,
        option,
        error_number,
    )


@lru_cache(maxsize=128)
def _log_live_settings(family: int, accepted: tuple[str, ...]) -> None:
    logger.info(
        "Gemini applied keepalive socket options: family=%s options=%s",
        family,
        accepted,
    )


class _KeepaliveBackend(httpcore.SyncBackend):
    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[httpcore.SOCKET_OPTION] | None = None,
    ) -> httpcore.NetworkStream:
        stream = super().connect_tcp(host, port, timeout, local_address)
        sock = stream.get_extra_info("socket")
        accepted = []
        for option in socket_options or ():
            try:
                sock.setsockopt(*option)
            except OSError as exc:
                error_number = getattr(exc, "winerror", None) or exc.errno
                if error_number not in {
                    errno.ENOPROTOOPT,
                    errno.ENOTSUP,
                    errno.EOPNOTSUPP,
                    errno.EINVAL,
                    errno.EPERM,
                    errno.EACCES,
                    errno.ENOSYS,
                    10013,  # WSAEACCES
                    10022,  # WSAEINVAL
                    10042,  # WSAENOPROTOOPT
                    10045,  # WSAEOPNOTSUPP
                }:
                    logger.warning(
                        "Gemini socket setup failed: family=%s option=%s errno=%s; "
                        "closing connection.",
                        sock.family,
                        option[:2],
                        error_number,
                    )
                    try:
                        stream.close()
                    except OSError:
                        pass
                    raise httpcore.ConnectError(
                        f"Gemini socket setup failed with errno={error_number}"
                    ) from exc
                _log_live_option_failure(sock.family, option[:2], error_number)
                if option[:2] == (socket.SOL_SOCKET, socket.SO_KEEPALIVE):
                    break
            else:
                accepted.append(repr(option))
        _log_live_settings(sock.family, tuple(accepted))
        return stream


class _KeepaliveTransport(httpx.HTTPTransport):
    def __init__(
        self, options: tuple[tuple[int, int, int], ...], verify: ssl.SSLContext
    ) -> None:
        # HTTPTransport does not expose a network_backend argument. Supply a
        # public HTTPcore pool with HTTPX's default limits and our socket setup.
        limits = httpx.Limits(
            max_connections=100,
            max_keepalive_connections=20,
            keepalive_expiry=5.0,
        )
        self._pool = httpcore.ConnectionPool(
            ssl_context=verify,
            max_connections=limits.max_connections,
            max_keepalive_connections=limits.max_keepalive_connections,
            keepalive_expiry=limits.keepalive_expiry,
            socket_options=options,
            network_backend=_KeepaliveBackend(),
        )


@lru_cache(maxsize=1)
def _keepalive_socket_options() -> tuple[tuple[int, int, int], ...]:
    candidates = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    # macOS names the idle interval TCP_KEEPALIVE instead of TCP_KEEPIDLE.
    idle_option = getattr(socket, "TCP_KEEPIDLE", None)
    if idle_option is None:
        idle_option = getattr(socket, "TCP_KEEPALIVE", None)
    if idle_option is not None:
        candidates.append((socket.IPPROTO_TCP, idle_option, 60))
    for name, value in (("TCP_KEEPINTVL", 15), ("TCP_KEEPCNT", 4)):
        option = getattr(socket, name, None)
        if option is not None:
            candidates.append((socket.IPPROTO_TCP, option, value))

    logger.info("Gemini keepalive candidate socket options: %s", candidates)
    return tuple(candidates)


def google_tls_context() -> ssl.SSLContext:
    """Validate TLS inputs without creating a client or making a request."""
    cert_directories = os.environ.get("SSL_CERT_DIR")
    for directory in (cert_directories or "").split(os.pathsep):
        if directory and (
            not os.path.isdir(directory) or not os.access(directory, os.R_OK | os.X_OK)
        ):
            raise ValueError(
                "SSL_CERT_DIR must contain existing, readable and searchable "
                "CA directories."
            )
    # Match the SDK's API-key TLS defaults, including both CA environment
    # settings, and share this context with its proxy and async clients.
    try:
        return ssl.create_default_context(
            cafile=os.environ.get("SSL_CERT_FILE", certifi.where()),
            capath=cert_directories,
        )
    except (OSError, ValueError) as exc:
        raise ValueError(
            "Invalid Gemini TLS configuration; check SSL_CERT_FILE and SSL_CERT_DIR."
        ) from exc


def google_http_client_args() -> dict[str, Any]:
    """Enable keepalive while preserving backend and environment proxy routing."""
    options = _keepalive_socket_options()
    if not options:
        return {}
    verify = google_tls_context()
    # Use httpx's own proxy patterns so NO_PROXY wildcards, domains, and ports
    # match the client's routing exactly, including system proxy settings.
    proxies = get_environment_proxies()
    for pattern, value in proxies.items():
        if value is None:
            try:
                bypass = httpx.URL(pattern)
                components = urlsplit(pattern)
                if (
                    bypass.path not in ("", "/")
                    or "?" in pattern
                    or "#" in pattern
                    or components.username is not None
                    or components.password is not None
                ):
                    raise ValueError("Ignored bypass URL components")
                if not bypass.host:
                    raise ValueError("Missing bypass host")
                port = bypass.port
                if port is not None and not 1 <= port <= 65535:
                    raise ValueError("Bypass port outside the valid range")
            except (ValueError, httpx.InvalidURL):
                raise ValueError(
                    "Invalid NO_PROXY proxy-bypass configuration."
                ) from None
            continue
        setting = pattern.split(":", 1)[0].upper() + "_PROXY"
        try:
            proxy = httpx.Proxy(value)
            if not proxy.url.host:
                raise ValueError("Missing proxy host")
            if proxy.url.port is not None and not 1 <= proxy.url.port <= 65535:
                raise ValueError("Proxy port outside the valid range")
        except (ValueError, OSError, httpx.InvalidURL):
            raise ValueError(f"Invalid {setting} proxy URL or configuration.") from None
    if any(proxy is not None for proxy in proxies.values()):
        # Supplying a default transport disables automatic proxy setup. Mount
        # direct routes instead, leaving proxy transports SDK-managed.
        direct_patterns = [
            pattern for pattern, proxy in proxies.items() if proxy is None
        ]
        # A scheme-specific proxy leaves other schemes direct. The fallback
        # sorts after scheme-specific mounts, but must not replace ALL_PROXY.
        if "all://" not in proxies:
            direct_patterns.append("all://")
        if not direct_patterns:
            return {"verify": verify}
        transport = _KeepaliveTransport(options, verify)
        mounts = dict.fromkeys(direct_patterns, transport)
        return {"verify": verify, "mounts": mounts}
    return {
        "verify": verify,
        "transport": _KeepaliveTransport(options, verify),
        # None selects the shared default transport while preserving HTTPX's
        # validation of bypass patterns even when no proxy is configured.
        "mounts": dict.fromkeys(proxies),
    }


def validate_google_client_settings() -> None:
    """Validate TLS, proxy URLs, and bypass patterns without network requests."""
    args = google_http_client_args()
    with ExitStack() as cleanup:
        transports = [args.get("transport"), *args.get("mounts", {}).values()]
        for transport in {item for item in transports if item is not None}:
            cleanup.callback(transport.close)
        for pattern, value in get_environment_proxies().items():
            if value is None:
                continue
            setting = pattern.split(":", 1)[0].upper() + "_PROXY"
            try:
                with httpx.HTTPTransport(proxy=value, verify=args.get("verify", True)):
                    pass
            except ImportError:
                raise ValueError(
                    f"{setting} requires optional SOCKS proxy support (socksio)."
                ) from None
            except (ValueError, OSError, httpx.InvalidURL):
                raise ValueError(
                    f"Invalid {setting} proxy URL or configuration."
                ) from None
        try:
            # Proxy transports were checked above; only validate the actual
            # client arguments and bypass mounts here, without building them again.
            with httpx.Client(trust_env=False, **args):
                pass
        except (ValueError, httpx.InvalidURL):
            raise ValueError("Invalid NO_PROXY proxy-bypass configuration.") from None
