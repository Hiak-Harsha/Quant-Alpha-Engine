"""Broker fee profiles, product-type rules (CNC/MIS), and sandbox adapter status."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from quant_alpha.paper.costs import FeeSchedule, classify_fee_instrument


@dataclass(frozen=True)
class BrokerProfile:
    """Real-world retail/institutional broker tariff & sandbox configuration."""

    broker_id: str
    display_name: str
    markets: tuple[str, ...]
    currency: str
    cnc_brokerage_rate: float
    cnc_flat_cap: float
    mis_brokerage_rate: float
    mis_flat_cap: float
    mis_leverage: float
    us_per_share_fee: float
    us_min_fee: float
    us_flat_zero: bool
    env_key_names: tuple[str, ...]
    notes: str


BROKER_PROFILES: Dict[str, BrokerProfile] = {
    "groww": BrokerProfile(
        broker_id="groww",
        display_name="Groww Trade API (India NSE/BSE)",
        markets=("INDIA",),
        currency="INR",
        cnc_brokerage_rate=0.001,
        cnc_flat_cap=20.0,
        mis_brokerage_rate=0.001,
        mis_flat_cap=20.0,
        mis_leverage=5.0,
        us_per_share_fee=0.0,
        us_min_fee=0.0,
        us_flat_zero=False,
        env_key_names=("GROWW_ACCESS_TOKEN",),
        notes="Groww Trade API v1 (Rs 20 cap / 0.1% equity CNC & MIS, 5x intraday margin); statutory STT/Stamp/NSE/SEBI/GST/DP.",
    ),
    "zerodha": BrokerProfile(
        broker_id="zerodha",
        display_name="Zerodha Kite (India NSE/BSE)",
        markets=("INDIA",),
        currency="INR",
        cnc_brokerage_rate=0.0,
        cnc_flat_cap=0.0,
        mis_brokerage_rate=0.0003,
        mis_flat_cap=20.0,
        mis_leverage=5.0,
        us_per_share_fee=0.0,
        us_min_fee=0.0,
        us_flat_zero=False,
        env_key_names=("ZERODHA_API_KEY", "ZERODHA_ACCESS_TOKEN"),
        notes="Rs 0 Equity Delivery (CNC); 0.03% capped at Rs 20/order for Intraday (MIS, 5x margin); statutory STT/Stamp/NSE/SEBI/GST/DP.",
    ),
    "upstox": BrokerProfile(
        broker_id="upstox",
        display_name="Upstox (India NSE/BSE)",
        markets=("INDIA",),
        currency="INR",
        cnc_brokerage_rate=0.001,
        cnc_flat_cap=20.0,
        mis_brokerage_rate=0.0005,
        mis_flat_cap=20.0,
        mis_leverage=5.0,
        us_per_share_fee=0.0,
        us_min_fee=0.0,
        us_flat_zero=False,
        env_key_names=("UPSTOX_API_KEY", "UPSTOX_ACCESS_TOKEN"),
        notes="Up to Rs 20/order CNC & MIS; 5x intraday margin; statutory STT/Stamp/NSE/SEBI/GST/DP.",
    ),
    "angelone": BrokerProfile(
        broker_id="angelone",
        display_name="Angel One SmartAPI (India NSE/BSE)",
        markets=("INDIA",),
        currency="INR",
        cnc_brokerage_rate=0.0,
        cnc_flat_cap=0.0,
        mis_brokerage_rate=0.0003,
        mis_flat_cap=20.0,
        mis_leverage=5.0,
        us_per_share_fee=0.0,
        us_min_fee=0.0,
        us_flat_zero=False,
        env_key_names=("ANGELONE_API_KEY", "ANGELONE_CLIENT_CODE"),
        notes="Rs 0 Equity Delivery (CNC); Rs 20 flat cap MIS Intraday; statutory Indian charges.",
    ),
    "alpaca": BrokerProfile(
        broker_id="alpaca",
        display_name="Alpaca Markets (US Paper / Live API)",
        markets=("US", "CRYPTO"),
        currency="USD",
        cnc_brokerage_rate=0.0,
        cnc_flat_cap=0.0,
        mis_brokerage_rate=0.0,
        mis_flat_cap=0.0,
        mis_leverage=4.0,
        us_per_share_fee=0.0,
        us_min_fee=0.0,
        us_flat_zero=True,
        env_key_names=("ALPACA_API_KEY", "ALPACA_SECRET_KEY"),
        notes="$0 commission US Equities (FINRA TAF / SEC regulatory fees on sell); 4x PDT intraday margin.",
    ),
    "ibkr": BrokerProfile(
        broker_id="ibkr",
        display_name="Interactive Brokers (Global / US)",
        markets=("US", "INDIA", "CROSS"),
        currency="USD",
        cnc_brokerage_rate=0.0005,
        cnc_flat_cap=20.0,
        mis_brokerage_rate=0.0003,
        mis_flat_cap=20.0,
        mis_leverage=4.0,
        us_per_share_fee=0.005,
        us_min_fee=1.0,
        us_flat_zero=False,
        env_key_names=("IBKR_TWS_HOST", "IBKR_ACCOUNT_ID"),
        notes="IBKR Pro Fixed ($0.005/share, $1.00 min) for US equities; multi-market global routing.",
    ),
    "simulated": BrokerProfile(
        broker_id="simulated",
        display_name="Quant Alpha Local Simulator",
        markets=("INDIA", "US", "CROSS"),
        currency="MULTI",
        cnc_brokerage_rate=0.0,
        cnc_flat_cap=0.0,
        mis_brokerage_rate=0.0003,
        mis_flat_cap=20.0,
        mis_leverage=5.0,
        us_per_share_fee=0.0,
        us_min_fee=0.0,
        us_flat_zero=False,
        env_key_names=(),
        notes="Local SQLite execution simulator with statutory Indian delivery/intraday and US/Crypto cost parity.",
    ),
}


def get_broker_profile(broker_id: str) -> BrokerProfile:
    """Resolve broker profile safely, falling back to 'simulated'."""
    return BROKER_PROFILES.get((broker_id or "simulated").strip().lower(), BROKER_PROFILES["simulated"])


def list_brokers_status() -> List[Dict[str, object]]:
    """Return all broker profiles with real environment credential readiness."""
    rows: List[Dict[str, object]] = []
    for b in BROKER_PROFILES.values():
        keys_present = bool(b.env_key_names) and all(bool(os.getenv(k, "").strip()) for k in b.env_key_names)
        rows.append(
            {
                "broker_id": b.broker_id,
                "display_name": b.display_name,
                "markets": list(b.markets),
                "currency": b.currency,
                "mis_leverage": b.mis_leverage,
                "sandbox_configured": keys_present,
                "mode": "SANDBOX_READY" if keys_present else "SIMULATED_LOCAL",
                "env_keys": list(b.env_key_names),
                "notes": b.notes,
            }
        )
    return rows


def compute_broker_order_fees(
    ticker: str,
    side: str,
    qty: float,
    notional_value: float,
    broker_id: str = "zerodha",
    product_type: str = "CNC",
    schedule: FeeSchedule = FeeSchedule(),
) -> Dict[str, float]:
    """Compute exact itemized brokerage & statutory fees for the selected broker & product (CNC/MIS)."""
    prof = get_broker_profile(broker_id)
    side_u = side.upper()
    prod_u = (product_type or "CNC").upper()
    val = max(0.0, float(notional_value))
    inst = classify_fee_instrument(ticker)

    if val <= 0.0:
        return {
            "brokerage": 0.0,
            "stt": 0.0,
            "stamp_duty": 0.0,
            "exchange_sebi": 0.0,
            "gst": 0.0,
            "dp_charge": 0.0,
            "total_fee": 0.0,
            "fee_bps": 0.0,
        }

    if inst in {"INDIA_EQUITY", "INDIA_ETF"}:
        if prod_u == "MIS":
            raw_brok = val * prof.mis_brokerage_rate
            brokerage = min(raw_brok, prof.mis_flat_cap) if prof.mis_flat_cap > 0 else raw_brok
            stt = round(val * 0.00025, 2) if side_u == "SELL" else 0.0  # 0.025% MIS sell-only STT
            stamp = val * 0.00003 if side_u == "BUY" else 0.0  # 0.003% MIS stamp duty
            dp = 0.0  # No DP charge for intraday MIS
        else:
            raw_brok = val * prof.cnc_brokerage_rate
            brokerage = min(raw_brok, prof.cnc_flat_cap) if prof.cnc_flat_cap > 0 else raw_brok
            if inst == "INDIA_EQUITY":
                stt = round(val * schedule.india_equity_stt_rate, 2)
            else:
                stt = round(val * schedule.india_etf_sell_stt_rate, 2) if side_u == "SELL" else 0.0
            stamp = val * schedule.india_stamp_duty_buy if side_u == "BUY" else 0.0
            dp = schedule.india_dp_sell_charge if side_u == "SELL" else 0.0

        exch_sebi = val * (schedule.india_exchange_txn_rate + schedule.india_sebi_rate)
        gst = (brokerage + exch_sebi) * schedule.india_gst_rate
        total = brokerage + stt + stamp + exch_sebi + gst + dp
    elif inst == "CRYPTO":
        brokerage = val * schedule.crypto_fee_rate
        stt = stamp = exch_sebi = gst = dp = 0.0
        total = brokerage
    else:
        if prof.us_per_share_fee > 0:
            brokerage = max(prof.us_min_fee, float(qty) * prof.us_per_share_fee)
            exch_sebi = (0.000166 * float(qty) + 0.0000278 * val) if side_u == "SELL" else 0.0
        elif prof.us_flat_zero:
            brokerage = 0.0
            exch_sebi = (0.000166 * float(qty) + 0.0000278 * val) if side_u == "SELL" else 0.0
        else:
            brokerage = val * schedule.us_global_fee_rate
            exch_sebi = 0.0
        stt = stamp = gst = dp = 0.0
        total = brokerage + exch_sebi

    return {
        "brokerage": round(brokerage, 2),
        "stt": round(stt, 2),
        "stamp_duty": round(stamp, 2),
        "exchange_sebi": round(exch_sebi, 2),
        "gst": round(gst, 2),
        "dp_charge": round(dp, 2),
        "total_fee": round(total, 2),
        "fee_bps": round((total / val) * 10000.0, 2),
    }


def execute_broker_api_order(
    broker_id: str,
    ticker: str,
    side: str,
    qty: float,
    order_type: str = "MARKET",
    product_type: str = "CNC",
    limit_price: float | None = None,
    stop_price: float | None = None,
) -> tuple[bool, str]:
    """Route an order to a configured live/paper broker REST API when credentials are present in .env."""
    import json
    import urllib.error
    import urllib.parse
    import urllib.request

    bid = (broker_id or "").strip().lower()
    prof = get_broker_profile(bid)
    if not prof.env_key_names:
        return False, f"'{prof.display_name}' is a local simulator only; no remote broker API endpoint."

    missing = [k for k in prof.env_key_names if not os.getenv(k, "").strip()]
    if missing:
        return False, f"{prof.display_name} credentials missing in .env: {', '.join(missing)}."

    side_u = side.upper()
    otype_u = order_type.upper()

    if bid == "alpaca":
        base_url = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets").rstrip("/")
        sym = ticker.replace("-USD", "/USD").upper()
        payload: Dict[str, object] = {
            "symbol": sym,
            "qty": str(qty),
            "side": side_u.lower(),
            "type": "market" if otype_u in {"MARKET", "BRACKET"} else otype_u.lower(),
            "time_in_force": "gtc" if "/" in sym else "day",
        }
        if otype_u == "LIMIT" and limit_price:
            payload["limit_price"] = str(limit_price)
        if otype_u == "STOP" and stop_price:
            payload["stop_price"] = str(stop_price)
        req = urllib.request.Request(
            f"{base_url}/v2/orders",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"].strip(),
                "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"].strip(),
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return True, f"Alpaca Paper Order Accepted: id={data.get('id')} status={data.get('status')}"
        except urllib.error.HTTPError as exc:
            return False, f"Alpaca API error ({exc.code}): {exc.read().decode('utf-8', errors='ignore')}"
        except Exception as exc:
            return False, f"Alpaca connection error: {exc}"

    if bid == "zerodha":
        api_key = os.environ["ZERODHA_API_KEY"].strip()
        access_token = os.environ["ZERODHA_ACCESS_TOKEN"].strip()
        exchange = "BSE" if ticker.upper().endswith(".BO") else "NSE"
        tradingsymbol = ticker.upper().replace(".NS", "").replace(".BO", "")
        form = urllib.parse.urlencode(
            {
                "tradingsymbol": tradingsymbol,
                "exchange": exchange,
                "transaction_type": side_u,
                "order_type": "MARKET" if otype_u in {"MARKET", "BRACKET"} else otype_u,
                "quantity": int(qty),
                "product": product_type.upper(),
                "validity": "DAY",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.kite.trade/orders/regular",
            data=form,
            method="POST",
            headers={
                "X-Kite-Version": "3",
                "Authorization": f"token {api_key}:{access_token}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                order_id = (data.get("data") or {}).get("order_id")
                return True, f"Zerodha Kite Order Placed: order_id={order_id}"
        except urllib.error.HTTPError as exc:
            return False, f"Zerodha Kite error ({exc.code}): {exc.read().decode('utf-8', errors='ignore')}"
        except Exception as exc:
            return False, f"Zerodha Kite connection error: {exc}"

    if bid == "groww":
        token = os.environ["GROWW_ACCESS_TOKEN"].strip()
        exchange = "BSE" if ticker.upper().endswith(".BO") else "NSE"
        tradingsymbol = ticker.upper().replace(".NS", "").replace(".BO", "")
        otype_map = {"MARKET": "MARKET", "LIMIT": "LIMIT", "STOP": "SL", "BRACKET": "MARKET"}
        payload_g: Dict[str, object] = {
            "trading_symbol": tradingsymbol,
            "quantity": int(qty),
            "validity": "DAY",
            "exchange": exchange,
            "segment": "CASH",
            "product": product_type.upper(),
            "order_type": otype_map.get(otype_u, "MARKET"),
            "transaction_type": side_u,
            "order_reference_id": f"qa-{tradingsymbol[:8]}-{int(qty)}",
        }
        if otype_u == "LIMIT" and limit_price:
            payload_g["price"] = float(limit_price)
        if otype_u == "STOP" and stop_price:
            payload_g["trigger_price"] = float(stop_price)
        req = urllib.request.Request(
            "https://api.groww.in/v1/order/create",
            data=json.dumps(payload_g).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "X-API-VERSION": "1.0",
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                oid = (data.get("payload") or {}).get("groww_order_id")
                return True, f"Groww Order Placed: groww_order_id={oid}"
        except urllib.error.HTTPError as exc:
            return False, f"Groww API error ({exc.code}): {exc.read().decode('utf-8', errors='ignore')}"
        except Exception as exc:
            return False, f"Groww connection error: {exc}"

    if bid == "upstox":
        token = os.environ["UPSTOX_ACCESS_TOKEN"].strip()
        payload_u = {
            "quantity": int(qty),
            "product": "I" if product_type.upper() == "MIS" else "D",
            "validity": "DAY",
            "price": float(limit_price or 0.0),
            "instrument_token": ticker.upper(),
            "order_type": "MARKET" if otype_u in {"MARKET", "BRACKET"} else otype_u,
            "transaction_type": side_u,
            "disclosed_quantity": 0,
            "trigger_price": float(stop_price or 0.0),
            "is_amo": False,
        }
        req = urllib.request.Request(
            "https://api.upstox.com/v2/order/place",
            data=json.dumps(payload_u).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return True, f"Upstox Order Placed: {data}"
        except urllib.error.HTTPError as exc:
            return False, f"Upstox API error ({exc.code}): {exc.read().decode('utf-8', errors='ignore')}"
        except Exception as exc:
            return False, f"Upstox connection error: {exc}"

    return False, f"Live REST routing for '{prof.display_name}' requires its SDK/gateway; use local simulator or Alpaca/Zerodha/Upstox."


def fetch_groww_account_snapshot(*, _allow_auto_totp: bool = True) -> Dict[str, object]:
    """Fetch live Groww margins, holdings, and positions using GROWW_ACCESS_TOKEN."""
    import json
    import urllib.error
    import urllib.request

    token = os.getenv("GROWW_ACCESS_TOKEN", "").strip()
    if not token:
        return {
            "connected": False,
            "error": "GROWW_ACCESS_TOKEN is not set in .env.",
            "margins": {},
            "holdings": [],
            "positions": [],
        }

    headers = {
        "Authorization": f"Bearer {token}",
        "X-API-VERSION": "1.0",
        "Accept": "application/json",
    }
    endpoints = {
        "margins": "https://api.groww.in/v1/margins/detail/user",
        "holdings": "https://api.groww.in/v1/holdings/user",
        "positions": "https://api.groww.in/v1/positions/user",
    }
    out: Dict[str, object] = {"connected": True, "error": None, "margins": {}, "holdings": [], "positions": []}
    errors: List[str] = []

    for key, url in endpoints.items():
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                payload = data.get("payload") if isinstance(data, dict) else data
                out[key] = payload if payload is not None else data
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            errors.append(f"{key}: HTTP {exc.code} {body[:180]}")
        except Exception as exc:
            errors.append(f"{key}: {exc}")

    if errors:
        if _allow_auto_totp and os.getenv("GROWW_TOTP_SECRET", "").strip():
            ok, _ = exchange_groww_totp_token()
            if ok:
                return fetch_groww_account_snapshot(_allow_auto_totp=False)
        out["connected"] = False
        out["error"] = " | ".join(errors)
    return out


def _upsert_env_vars(updates: Dict[str, str]) -> None:
    """Safely update or append key=value pairs in the project .env file if it exists."""
    from pathlib import Path

    env_path = Path(__file__).resolve().parents[3] / ".env"
    if not env_path.exists():
        return
    lines = env_path.read_text(encoding="utf-8").splitlines()
    remaining = dict(updates)
    new_lines: List[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            new_lines.append(line)
            continue
        k = line.split("=", 1)[0].strip()
        if k in remaining:
            new_lines.append(f"{k}={remaining.pop(k)}")
        else:
            new_lines.append(line)
    for k, v in remaining.items():
        new_lines.append(f"{k}={v}")
    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def exchange_groww_totp_token(
    totp_code: Optional[str] = None,
    api_key: Optional[str] = None,
    totp_secret: Optional[str] = None,
) -> Tuple[bool, str]:
    """Exchange a Groww `auth-totp` API key + 6-digit TOTP (or GROWW_TOTP_SECRET) for a live session Access Token."""
    secret = (totp_secret or os.getenv("GROWW_TOTP_SECRET") or "").strip()
    code = str(totp_code or "").strip()
    if not code and secret:
        try:
            import pyotp

            code = pyotp.TOTP(secret).now()
        except Exception as exc:
            return False, f"Failed generating TOTP from GROWW_TOTP_SECRET: {exc}"
    if not code.isdigit() or len(code) != 6:
        return False, "TOTP must be a 6-digit numeric code (or set GROWW_TOTP_SECRET)."

    raw_key = (api_key or os.getenv("GROWW_API_KEY") or os.getenv("GROWW_ACCESS_TOKEN") or "").strip()
    if not raw_key:
        return False, "Neither GROWW_API_KEY nor GROWW_ACCESS_TOKEN is set in .env."

    try:
        from growwapi import GrowwAPI
    except Exception as exc:
        return False, f"growwapi package is unavailable: {exc}"

    try:
        session_token = GrowwAPI.get_access_token(api_key=raw_key, totp=code)
    except Exception as exc:
        return False, f"Groww TOTP exchange failed: {exc}"

    if not session_token or not isinstance(session_token, str):
        return False, "Groww API did not return a valid session token."

    env_updates: Dict[str, str] = {"GROWW_ACCESS_TOKEN": session_token}
    if api_key and api_key.strip():
        os.environ["GROWW_API_KEY"] = api_key.strip()
        env_updates["GROWW_API_KEY"] = api_key.strip()
    elif not os.getenv("GROWW_API_KEY", "").strip():
        os.environ["GROWW_API_KEY"] = raw_key
        env_updates["GROWW_API_KEY"] = raw_key
    if totp_secret and totp_secret.strip():
        os.environ["GROWW_TOTP_SECRET"] = totp_secret.strip()
        env_updates["GROWW_TOTP_SECRET"] = totp_secret.strip()
    os.environ["GROWW_ACCESS_TOKEN"] = session_token
    _upsert_env_vars(env_updates)
    return True, "Groww session Access Token activated."
