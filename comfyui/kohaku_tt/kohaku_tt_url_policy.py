"""Shared stdlib-only loopback URL policy for catalogs and render/control requests."""

import ipaddress
from urllib.parse import urlsplit


def loopback_base_url(base_url):
    """Build the one permitted upstream URL from a local server base URL."""
    if (
        not isinstance(base_url, str)
        or not base_url
        or len(base_url) > 512
        or base_url != base_url.strip()
    ):
        raise ValueError("server must be an HTTP loopback base URL")
    if any(ord(char) < 32 for char in base_url) or "\\" in base_url:
        raise ValueError("server must be an HTTP loopback base URL")

    try:
        parsed = urlsplit(base_url)
        parsed_port = parsed.port
        port = 80 if parsed_port is None else parsed_port
    except ValueError as exc:
        raise ValueError("server must be an HTTP loopback base URL") from exc

    invalid_base = (
        parsed.scheme.lower() != "http"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in ("", "/")
        or not 1 <= port <= 65535
    )
    if invalid_base:
        raise ValueError(
            "server must be an HTTP loopback base URL without credentials or a path"
        )

    host = parsed.hostname
    if not host or "%" in host:
        raise ValueError("server must be an HTTP loopback base URL")
    if host.lower() == "localhost":
        host = "127.0.0.1"
    else:
        try:
            address = ipaddress.ip_address(host)
        except ValueError as exc:
            raise ValueError(
                "server must use a numeric loopback address or localhost"
            ) from exc
        if not address.is_loopback:
            raise ValueError("server must use a numeric loopback address or localhost")
        host = address.compressed
        if address.version == 6:
            host = f"[{host}]"

    return f"http://{host}:{port}"
