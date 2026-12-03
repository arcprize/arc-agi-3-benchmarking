"""HTTP transport settings for long-running Gemini requests."""

from __future__ import annotations

import errno
import logging
import socket
from functools import lru_cache
from threading import Lock

import httpx
from httpx._utils import get_environment_proxies

logger = logging.getLogger(__name__)


class _KeepaliveTransport(httpx.HTTPTransport):
    """Fall back only for socket-option errors before a request is sent."""

    def __init__(self, options: tuple[tuple[int, int, int], ...]):
        super().__init__(socket_options=options)
        self._fallback: httpx.HTTPTransport | None = None
        self._fallback_lock = Lock()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if self._fallback is not None:
            return self._fallback.handle_request(request)
        try:
            return super().handle_request(request)
        except httpx.ConnectError as exc:
            cause: BaseException | None = exc
            while cause is not None:
                if isinstance(cause, OSError) and cause.errno in {
                    errno.ENOPROTOOPT,
                    errno.EINVAL,
                    errno.ENOTSUP,
                }:
                    break
                cause = cause.__cause__ or next(
                    (arg for arg in cause.args if isinstance(arg, OSError)), None
                )
            else:
                raise
            with self._fallback_lock:
                if self._fallback is None:
                    logger.warning(
                        "Gemini connection rejected socket tuning: errno=%s; "
                        "retrying connection with default socket settings.",
                        cause.errno,
                    )
                    self._fallback = httpx.HTTPTransport()
            # ConnectError occurs before HTTP request bytes are written. Never
            # retry read/write errors here, which could duplicate a generation.
            return self._fallback.handle_request(request)

    def close(self) -> None:
        try:
            super().close()
        finally:
            if self._fallback is not None:
                self._fallback.close()

    def __exit__(self, *_args: object) -> None:
        self.close()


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
    accepted = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            for option in candidates:
                try:
                    probe.setsockopt(*option)
                except OSError as exc:
                    logger.warning(
                        "Gemini keepalive socket option rejected: option=%s errno=%s",
                        option,
                        exc.errno,
                    )
                    if option == candidates[0]:
                        logger.warning("Gemini TCP keepalive is unavailable.")
                        return ()
                else:
                    accepted.append(option)
    except OSError as exc:
        logger.warning(
            "Gemini keepalive socket probe failed: errno=%s; "
            "using default socket settings.",
            exc.errno,
        )
        return ()
    logger.info("Gemini keepalive accepted socket options: %s", accepted)
    return tuple(accepted)


def google_http_client_args() -> dict[str, object]:
    """Enable keepalive while preserving backend and environment proxy routing."""
    options = _keepalive_socket_options()
    if not options:
        return {}
    # Use httpx's own proxy patterns so NO_PROXY wildcards, domains, and ports
    # match the client's routing exactly, including system proxy settings.
    proxies = get_environment_proxies()
    if any(proxy is not None for proxy in proxies.values()):
        # Supplying a default transport disables automatic proxy setup. Mount
        # direct routes instead, leaving proxy transports SDK-managed.
        mounts = {
            pattern: _KeepaliveTransport(options)
            for pattern, proxy in proxies.items()
            if proxy is None
        }
        # A scheme-specific proxy leaves other schemes direct. The fallback
        # sorts after scheme-specific mounts, but must not replace ALL_PROXY.
        if "all://" not in proxies:
            mounts["all://"] = _KeepaliveTransport(options)
        return {"mounts": mounts}
    return {"transport": _KeepaliveTransport(options)}
