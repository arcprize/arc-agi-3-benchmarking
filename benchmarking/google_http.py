"""TCP keepalive for synchronous, proxy-free native Gemini clients."""

from __future__ import annotations

import logging
import os
import socket
import ssl
from functools import lru_cache
from urllib.request import getproxies

import certifi
import httpx

logger = logging.getLogger(__name__)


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

    accepted = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            for option in candidates:
                try:
                    probe.setsockopt(*option)
                except OSError:
                    logger.warning("Gemini socket option unavailable: %s", option)
                    if option == candidates[0]:
                        return ()
                else:
                    accepted.append(option)
    except OSError:
        logger.warning("Gemini keepalive check unavailable; using SDK transport.")
        return ()
    logger.info("Gemini keepalive socket options: %s", accepted)
    return tuple(accepted)


def google_http_client_args() -> dict[str, object]:
    """Use HTTPX's public transport API without changing SDK proxy routing."""
    # A supplied transport disables HTTPX's automatic proxy setup. Leave all
    # proxy configurations, including NO_PROXY bypasses, entirely SDK-managed.
    proxies = getproxies()
    if any(proxies.get(scheme) for scheme in ("http", "https", "all")):
        return {}
    options = _keepalive_socket_options()
    if not options:
        return {}
    # Mirror the SDK's CA settings and use one context for the sync client and
    # its custom transport; HTTPX otherwise builds a separate transport context.
    verify = ssl.create_default_context(
        cafile=os.environ.get("SSL_CERT_FILE", certifi.where()),
        capath=os.environ.get("SSL_CERT_DIR"),
    )
    return {
        "verify": verify,
        "transport": httpx.HTTPTransport(verify=verify, socket_options=options),
    }
