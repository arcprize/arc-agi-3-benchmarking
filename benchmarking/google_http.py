"""HTTP transport settings for long-running Gemini requests."""

from __future__ import annotations

import logging
import os
import socket
import ssl
from collections.abc import Iterable
from functools import lru_cache

import certifi
import httpcore
import httpx
from httpx._utils import get_environment_proxies

logger = logging.getLogger(__name__)


@lru_cache(maxsize=128)
def _log_live_option_failure(option: tuple[int, int], error_number: int | None) -> None:
    logger.warning(
        "Gemini live socket option rejected: option=%s errno=%s; "
        "retaining accepted settings without retrying the request.",
        option,
        error_number,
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
        for option in socket_options or ():
            try:
                sock.setsockopt(*option)
            except OSError as exc:
                _log_live_option_failure(option[:2], exc.errno)
                if option[:2] == (socket.SOL_SOCKET, socket.SO_KEEPALIVE):
                    break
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

    # Defined constants can still be unsupported by the running kernel. Check
    # once on an unconnected socket so optional tuning cannot break requests.
    families = [socket.AF_INET]
    ipv6 = getattr(socket, "AF_INET6", None)
    if ipv6 is not None:
        families.append(ipv6)
    for family in families:
        accepted = []
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                for option in candidates:
                    try:
                        probe.setsockopt(*option)
                    except OSError as exc:
                        logger.warning(
                            "Gemini keepalive socket option rejected: "
                            "family=%s option=%s errno=%s",
                            family,
                            option,
                            exc.errno,
                        )
                        if option == candidates[0]:
                            break
                    else:
                        accepted.append(option)
        except OSError as exc:
            logger.warning(
                "Gemini keepalive socket probe failed: family=%s errno=%s",
                family,
                exc.errno,
            )
            continue
        if accepted:
            logger.info("Gemini keepalive accepted socket options: %s", accepted)
            return tuple(accepted)
    logger.warning(
        "Gemini TCP keepalive is unavailable; using default socket settings."
    )
    return ()


def google_http_client_args() -> dict[str, object]:
    """Enable keepalive while preserving backend and environment proxy routing."""
    options = _keepalive_socket_options()
    if not options:
        return {}
    # Match the SDK's API-key TLS defaults, including both CA environment
    # settings, and share this context with its proxy and async clients.
    verify = ssl.create_default_context(
        cafile=os.environ.get("SSL_CERT_FILE", certifi.where()),
        capath=os.environ.get("SSL_CERT_DIR"),
    )
    # Use httpx's own proxy patterns so NO_PROXY wildcards, domains, and ports
    # match the client's routing exactly, including system proxy settings.
    proxies = get_environment_proxies()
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
    return {"verify": verify, "transport": _KeepaliveTransport(options, verify)}
