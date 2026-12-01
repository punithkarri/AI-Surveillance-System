"""
WebRTC ICE / TURN Configuration Resolver
========================================
Resolves STUN and TURN server configuration from environment variables /
Hugging Face Space Secrets without hardcoding or exposing any credentials.

Supports (in priority order):
1. Cloudflare Realtime TURN (CLOUDFLARE_TURN_KEY_ID + CLOUDFLARE_TURN_KEY_API_TOKEN)
2. Metered TURN REST API (METERED_TURN_DOMAIN + METERED_TURN_API_KEY)
3. Custom TURN server (WEBRTC_TURN_URLS + WEBRTC_TURN_USERNAME + WEBRTC_TURN_CREDENTIAL)
4. Twilio NTS (TWILIO_ACCOUNT_SID + TWILIO_AUTH_TOKEN)
5. STUN-only fallback (public Cloudflare & Google STUN)
"""

import copy
import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import streamlit as st

logger = logging.getLogger(__name__)

# Short-lived TURN credentials (1 hour TTL) cached server-side for 30 minutes
# so permanent API tokens stay on the server and public traffic cannot spam REST APIs.
CLOUDFLARE_CRED_TTL_SECONDS = 3600
SERVER_CACHE_TTL_SECONDS = 1800

DEFAULT_STUN_SERVERS: List[Dict[str, Any]] = [
    {
        "urls": [
            "stun:stun.cloudflare.com:3478",
            "stun:stun.l.google.com:19302",
            "stun:stun1.l.google.com:19302",
        ]
    }
]


@dataclass
class WebRtcIceStatus:
    frontend_rtc_configuration: Dict[str, Any]
    server_rtc_configuration: Dict[str, Any]
    turn_configured: bool
    provider: str
    error: Optional[str] = None


def _turn_uri_sort_key(uri: str) -> tuple[int, int]:
    """Rank TURN URIs so aiortc picks TCP/TLS port 443 before UDP inside cloud containers."""
    lower = uri.lower()
    if lower.startswith("turns:"):
        port_rank = 0 if ":443" in lower else 1
        return (0, port_rank)
    if lower.startswith("turn:") and "transport=tcp" in lower:
        port_rank = 0 if ":443" in lower else (1 if ":80" in lower else 2)
        return (1, port_rank)
    if lower.startswith("turn:"):
        return (2, 0)
    return (3, 0)


def prioritize_tcp_turn_servers(ice_servers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Reorder TURN URIs for aiortc server_rtc_configuration.

    aiortc only connects to the FIRST turn/turns URI it encounters in iceServers.
    Cloud containers (such as Hugging Face Spaces) often restrict outbound/inbound
    UDP ports, so prioritizing turns:/TCP over port 443 avoids UDP timeouts.
    """
    reordered: List[Dict[str, Any]] = []
    for server in ice_servers:
        entry = copy.deepcopy(server)
        urls = entry.get("urls")
        if isinstance(urls, list):
            entry["urls"] = sorted(urls, key=_turn_uri_sort_key)
        reordered.append(entry)

    def _entry_rank(srv: Dict[str, Any]) -> int:
        urls = srv.get("urls", [])
        if isinstance(urls, str):
            urls = [urls]
        if not urls:
            return 9
        return min(_turn_uri_sort_key(u)[0] for u in urls)

    return sorted(reordered, key=_entry_rank)


def _has_turn_entry(ice_servers: List[Dict[str, Any]]) -> bool:
    for server in ice_servers:
        urls = server.get("urls", [])
        if isinstance(urls, str):
            urls = [urls]
        if any(str(u).lower().startswith(("turn:", "turns:")) for u in urls):
            return True
    return False


@st.cache_data(ttl=SERVER_CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_cloudflare_ice_servers(turn_key_id: str, turn_key_api_token: str) -> List[Dict[str, Any]]:
    """Mint short-lived temporary ICE server credentials via Cloudflare Realtime TURN."""
    endpoint = (
        "https://rtc.live.cloudflare.com/v1/turn/keys/"
        f"{urllib.parse.quote(turn_key_id, safe='')}/credentials/generate-ice-servers"
    )
    req = urllib.request.Request(
        endpoint,
        data=json.dumps({"ttl": CLOUDFLARE_CRED_TTL_SECONDS}).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {turn_key_api_token}",
            "Content-Type": "application/json",
            "User-Agent": "streamlit-webrtc",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status not in (200, 201):
                raise RuntimeError(f"Cloudflare TURN API returned HTTP {resp.status}")
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Cloudflare TURN API HTTP {exc.code}: {exc.reason}") from None
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Cloudflare TURN API connection error: {exc.reason if hasattr(exc, 'reason') else exc}") from None

    ice_servers = body.get("iceServers")
    if not isinstance(ice_servers, list) or not ice_servers:
        raise RuntimeError("Cloudflare TURN API returned no iceServers")
    return [dict(s) for s in ice_servers]


@st.cache_data(ttl=SERVER_CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_metered_ice_servers(domain: str, api_key: str) -> List[Dict[str, Any]]:
    clean_domain = domain.strip().removeprefix("https://").removeprefix("http://").strip("/")
    url = f"https://{clean_domain}/api/v1/turn/credentials?apiKey={urllib.parse.quote(api_key, safe='')}"
    req = urllib.request.Request(url, headers={"User-Agent": "hawkeye-webrtc"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Metered TURN API returned HTTP {resp.status}")
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Metered TURN API HTTP {exc.code}: {exc.reason}") from None
    except (urllib.error.URLError, TimeoutError):
        raise RuntimeError("Metered TURN API connection error") from None

    if not isinstance(payload, list) or not payload:
        raise RuntimeError("Metered TURN API returned an empty or invalid iceServers list")
    return payload


def resolve_webrtc_ice_status() -> WebRtcIceStatus:
    """Resolve frontend & server RTCConfiguration from secure environment secrets."""
    errors: List[str] = []

    # 1. Cloudflare Realtime TURN (recommended free tier: 1 TB/month)
    cf_id = os.getenv("CLOUDFLARE_TURN_KEY_ID", "").strip()
    cf_token = os.getenv("CLOUDFLARE_TURN_KEY_API_TOKEN", "").strip()
    if cf_id and cf_token:
        try:
            servers = _fetch_cloudflare_ice_servers(cf_id, cf_token)
            if _has_turn_entry(servers):
                return WebRtcIceStatus(
                    frontend_rtc_configuration={"iceServers": servers},
                    server_rtc_configuration={"iceServers": prioritize_tcp_turn_servers(servers)},
                    turn_configured=True,
                    provider="Cloudflare Realtime TURN",
                )
            errors.append("Cloudflare TURN returned no relay URLs.")
        except Exception as exc:
            logger.warning("Cloudflare TURN credential lookup failed: %s", exc)
            errors.append(str(exc))
    elif cf_id or cf_token:
        errors.append("Partial Cloudflare TURN config: set both CLOUDFLARE_TURN_KEY_ID and CLOUDFLARE_TURN_KEY_API_TOKEN.")

    # 2. Metered TURN REST API
    metered_domain = os.getenv("METERED_TURN_DOMAIN", "").strip()
    metered_key = os.getenv("METERED_TURN_API_KEY", "").strip()
    if metered_domain and metered_key:
        try:
            servers = _fetch_metered_ice_servers(metered_domain, metered_key)
            if _has_turn_entry(servers):
                return WebRtcIceStatus(
                    frontend_rtc_configuration={"iceServers": servers},
                    server_rtc_configuration={"iceServers": prioritize_tcp_turn_servers(servers)},
                    turn_configured=True,
                    provider="Metered TURN",
                )
            errors.append("Metered TURN returned no relay URLs.")
        except Exception as exc:
            logger.warning("Metered TURN lookup failed: %s", exc)
            errors.append(str(exc))
    elif metered_domain or metered_key:
        errors.append("Partial Metered TURN config: set both METERED_TURN_DOMAIN and METERED_TURN_API_KEY.")

    # 3. Custom TURN server credentials via HF Space Secrets
    turn_urls_raw = os.getenv("WEBRTC_TURN_URLS", "").strip()
    turn_user = os.getenv("WEBRTC_TURN_USERNAME", "").strip()
    turn_cred = os.getenv("WEBRTC_TURN_CREDENTIAL", "").strip()
    if turn_urls_raw and turn_user and turn_cred:
        urls = [u.strip() for u in turn_urls_raw.split(",") if u.strip()]
        if urls:
            servers = copy.deepcopy(DEFAULT_STUN_SERVERS) + [
                {"urls": urls, "username": turn_user, "credential": turn_cred}
            ]
            return WebRtcIceStatus(
                frontend_rtc_configuration={"iceServers": servers},
                server_rtc_configuration={"iceServers": prioritize_tcp_turn_servers(servers)},
                turn_configured=True,
                provider="Custom TURN",
            )
    elif turn_urls_raw or turn_user or turn_cred:
        errors.append("Partial custom TURN config: set WEBRTC_TURN_URLS, WEBRTC_TURN_USERNAME, and WEBRTC_TURN_CREDENTIAL.")

    # 4. Twilio NTS (optional)
    tw_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    tw_tok = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    if tw_sid and tw_tok:
        try:
            from streamlit_webrtc.credentials import get_twilio_ice_servers

            servers = [dict(s) for s in get_twilio_ice_servers(tw_sid, tw_tok)]
            if _has_turn_entry(servers):
                return WebRtcIceStatus(
                    frontend_rtc_configuration={"iceServers": servers},
                    server_rtc_configuration={"iceServers": prioritize_tcp_turn_servers(servers)},
                    turn_configured=True,
                    provider="Twilio TURN",
                )
        except Exception as exc:
            logger.warning("Twilio TURN lookup failed: %s", exc)
            errors.append("Twilio TURN lookup failed")

    # 5. Fallback to STUN-only
    fallback = copy.deepcopy(DEFAULT_STUN_SERVERS)
    return WebRtcIceStatus(
        frontend_rtc_configuration={"iceServers": fallback},
        server_rtc_configuration={"iceServers": fallback},
        turn_configured=False,
        provider="STUN-only (No TURN Relay)",
        error=" | ".join(errors) if errors else None,
    )
