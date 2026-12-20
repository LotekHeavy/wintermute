"""Local MaxMind GeoLite2-City lookup for the Wintermute Web-BFF."""

from __future__ import annotations

import ipaddress
import logging
from pathlib import Path
from typing import Any

from fastapi import Request
import geoip2.database
import geoip2.errors

logger = logging.getLogger(__name__)


def _parse_global_ip(raw_ip: str | None) -> str | None:
    if not raw_ip:
        return None
    candidate = raw_ip.strip()
    if not candidate:
        return None
    # Strip IPv6 brackets if present (e.g. "[2001:db8::1]")
    if candidate.startswith("[") and "]" in candidate:
        candidate = candidate[1 : candidate.index("]")]
    elif candidate.count(":") == 1 and "." in candidate:
        # Handle IPv4:port
        candidate = candidate.split(":", 1)[0]
    try:
        ip_obj = ipaddress.ip_address(candidate)
    except ValueError:
        return None
    if not ip_obj.is_global:
        return None
    return str(ip_obj)


def extract_client_ip(request: Request) -> str | None:
    """Return the first global (non-private/non-loopback) client IP from request headers."""
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        for part in xff.split(","):
            parsed = _parse_global_ip(part)
            if parsed is not None:
                return parsed

    x_real = _parse_global_ip(request.headers.get("x-real-ip"))
    if x_real is not None:
        return x_real

    if request.client and request.client.host:
        return _parse_global_ip(request.client.host)
    return None


class GeoIPResolver:
    """Lazy MaxMind MMDB reader with graceful degradation when the DB file is absent."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._reader: geoip2.database.Reader | None = None
        self._init_attempted = False

    def _get_reader(self) -> geoip2.database.Reader | None:
        if self._reader is not None:
            return self._reader
        if self._init_attempted:
            return None
        self._init_attempted = True
        if not self._db_path.is_file():
            logger.info("GeoIP database not found at %s; IP geolocation disabled.", self._db_path)
            return None
        try:
            self._reader = geoip2.database.Reader(str(self._db_path))
        except Exception as exc:
            logger.warning("Failed to open GeoIP database %s: %s", self._db_path, exc)
            return None
        return self._reader

    def lookup_ip(self, ip: str) -> dict[str, Any] | None:
        """Resolve a public IP address to a UserLocation-compatible dict."""
        parsed = _parse_global_ip(ip)
        if parsed is None:
            return None
        reader = self._get_reader()
        if reader is None:
            return None
        try:
            resp = reader.city(parsed)
        except (geoip2.errors.AddressNotFoundError, ValueError):
            return None
        except Exception as exc:
            logger.debug("GeoIP lookup error for %s: %s", parsed, exc)
            return None

        city = resp.city.name or None
        region = resp.subdivisions.most_specific.name or None
        country = resp.country.name or None
        country_code = resp.country.iso_code or None
        postal_code = resp.postal.code or None
        lat = resp.location.latitude
        lon = resp.location.longitude
        tz = resp.location.time_zone or None

        if not any([city, region, country, lat is not None and lon is not None]):
            return None

        label_parts = [p for p in [city, region if region != city else None, country] if p]
        return {
            "source": "ip_geoip",
            "label": ", ".join(label_parts) if label_parts else None,
            "city": city,
            "region": region,
            "country": country,
            "country_code": country_code.upper() if country_code else None,
            "postal_code": postal_code,
            "latitude": float(lat) if lat is not None else None,
            "longitude": float(lon) if lon is not None else None,
            "timezone": tz,
        }

    def lookup_request(self, request: Request) -> dict[str, Any] | None:
        """Extract client IP from request and resolve it via GeoIP."""
        client_ip = extract_client_ip(request)
        if client_ip is None:
            return None
        return self.lookup_ip(client_ip)

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()
            self._reader = None
