import os
import sys
import csv
import json
import time
import warnings
import importlib.util
from datetime import datetime, timezone, timedelta

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import yfinance as yf
import requests

# Compatibility shims for unmodified 2018-era upstream scripts
sys.modules["fix_yahoo_finance"] = yf
if not hasattr(pd.DataFrame, "append"):
    pd.DataFrame.append = lambda self, other, ignore_index=False, **kw: pd.concat(
        [self, other], ignore_index=ignore_index
    )

# ==================== ARENA SETTINGS (NO CUSTOM STRATEGY LOGIC) ====================
UPSTREAM_DIR = "upstream_repo"
TEST_DAYS = 14
INITIAL_CAPITAL = 100000.0
MAX_SLOTS = 5
FEE_ONE_WAY = 0.0015  # ~0.30% round-trip NSE delivery charges
BATCH_SIZE = 50

DATA_DIR = "data"
STATE_FILE = os.path.join(DATA_DIR, "arena_state.json")
TRADES_CSV = os.path.join(DATA_DIR, "trades_log.csv")
LEADERBOARD_MD = "LEADERBOARD.md"
NIFTY500_CSV = "ind_nifty500list.csv"  # Optional: upload CSV in root to scan full Nifty 500

DEFAULT_TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "LT.NS", "BAJFINANCE.NS",
    "AXISBANK.NS", "KOTAKBANK.NS", "SUNPHARMA.NS", "TITAN.NS", "MARUTI.NS",
    "TATAMOTORS.NS", "NTPC.NS", "POWERGRID.NS", "M&M.NS", "HCLTECH.NS",
    "ULTRACEMCO.NS", "ADANIPORTS.NS", "ONGC.NS", "COALINDIA.NS", "TATASTEEL.NS",
    "BAJAJFINSV.NS", "JSWSTEEL.NS", "HINDALCO.NS", "GRASIM.NS", "CIPLA.NS",
    "DRREDDY.NS", "TRENT.NS", "BEL.NS", "HAL.NS", "BHEL.NS",
    "DLF.NS", "ZOMATO.NS", "DIXON.NS", "POLYCAB.NS", "CUMMINSIND.NS",
    "ABB.NS", "SIEMENS.NS", "CGPOWER.NS", "TVSMOTOR.NS", "BAJAJ-AUTO.NS",
    "CHOLAFIN.NS", "SHRIRAMFIN.NS", "INDIGO.NS", "VBL.NS", "PFC.NS"
]

IST = timezone(timedelta(hours=5, minutes=30))


# ==================== LOAD EXACT UNMODIFIED UPSTREAM MODULES ====================
def load_upstream_module(filename):
    path = os.path.join(UPSTREAM_DIR, filename)
    spec = importlib.util.spec_from_file_location(filename.replace(" ", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def extract_signal(out, sig_col, pos_col=None):
    if pos_col and pos_col in out.columns:
        vals = set(out[sig_col].dropna().unique().tolist())
        if vals.issubset({0, 1, 0.0, 1.0}):
            v = out[pos_col].iloc[-1]
            return 0 if pd.isna(v) else int(np.sign(v))
    v = out[sig_col].iloc[-1]
    return 0 if pd.isna(v) else int(np.sign(v))


def build_exact_strategies():
    strats = {}

    try:
        ao_mod = load_upstream_module("Awesome Oscillator backtest.py")

        def run_ewmacd(df):
            out = ao_mod.signal_generation(df.copy(), ao_mod.ewmacd, 12, 26)
            return extract_signal(out, "macd signals", "macd positions")

        def run_awesome(df):
            out = ao_mod.awesome_signal_generation(df.copy(), ao_mod.awesome_ma)
            return extract_signal(out, "awesome signals", "awesome positions")

        strats["Repo_MACD_Oscillator"] = run_ewmacd
        strats["Repo_Awesome_Oscillator"] = run_awesome
    except Exception as e:
        print(f"Skip Awesome/MACD module: {e}")

    try:
        psar_mod = load_upstream_module("Parabolic SAR backtest.py")

        def run_psar(df):
            d = df[["Open", "High", "Low", "Close"]].copy().reset_index(drop=True)
            out = psar_mod.signal_generation(d, psar_mod.parabolic_sar)
            return extract_signal(out, "signals", "positions")

        strats["Repo_Parabolic_SAR"] = run_psar
    except Exception as e:
        print(f"Skip Parabolic SAR module: {e}")

    try:
        rsi_mod = load_upstream_module("RSI Pattern Recognition backtest.py")

        def run_rsi_pattern(df):
            d = df[["Open", "High", "Low", "Close"]].copy().reset_index(drop=True)
            out = rsi_mod.signal_generation(d, rsi_mod.rsi, n=14)
            return extract_signal(out, "signals", "positions")

        strats["Repo_RSI_Pattern"] = run_rsi_pattern
    except Exception as e:
        print(f"Skip RSI Pattern module: {e}")

    try:
        bb_mod = load_upstream_module("Bollinger Bands Pattern Recognition backtest.py")

        def run_bb_pattern(df):
            d = pd.DataFrame({"price": df["Close"].to_numpy()})
            out = bb_mod.signal_generation(d, bb_mod.bollinger_bands)
            return extract_signal(out, "signals", "positions")

        strats["Repo_Bollinger_W_Pattern"] = run_bb_pattern
    except Exception as e:
        print(f"Skip Bollinger Pattern module: {e}")

    try:
        ha_mod = load_upstream_module("Heikin-Ashi backtest.py")

        def run_heikin_ashi(df):
            d = df[["Open", "High", "Low", "Close"]].copy().reset_index(drop=True)
            out = ha_mod.signal_generation(d, ha_mod.heikin_ashi, 3)
            return extract_signal(out, "signals", "positions")

        strats["Repo_Heikin_Ashi"] = run_heikin_ashi
    except Exception as e:
        print(f"Skip Heikin-Ashi module: {e}")

    return strats


# ==================== NSE DATA FETCH (DAILY 1D) ====================
def load_tickers():
    if os.path.exists(NIFTY500_CSV):
        try:
            df = pd.read_csv(NIFTY500_CSV)
            if "Series" in df.columns:
                df = df[df["Series"].astype(str).str.strip() == "EQ"]
            col = "Symbol" if "Symbol" in df.columns else df.columns[0]
            syms = [
                f"{str(s).strip()}.NS"
                for s in df[col].dropna().unique()
                if not str(s).strip().startswith("DUMMY")
            ]
            if len(syms) >= 20:
                return syms
        except Exception:
            pass
    return DEFAULT_TICKERS


def fetch_market_data(tickers):
    data = {}
    for i in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[i:i + BATCH_SIZE]
        try:
            raw = yf.download(
                tickers=batch,
                period="1y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            is_multi = isinstance(raw.columns, pd.MultiIndex)
            for t in batch:
                try:
                    df = raw[t].copy() if is_multi and t in raw.columns.get_level_values(0) else raw.copy()
                    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
                    if len(df) >= 120:
                        data[t] = df
                except Exception:
                    continue
        except Exception:
            pass
        time.sleep(1.5)
    return data


# ==================== VIRTUAL PAPER LEDGER ====================
def load_state(strategy_names):
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            state = json.load(f)
        for name in strategy_names:
            if name not in state["strategies"]:
                state["strategies"][name] = {
                    "cash": INITIAL_CAPITAL,
                    "realized_pnl": 0.0,
                    "wins": 0,
                    "losses": 0,
                    "peak_equity": INITIAL_CAPITAL,
                    "max_dd_pct": 0.0,
                    "errors": 0,
                    "positions": {},
                }
        return state
    return {
        "start_date": datetime.now(IST).strftime("%Y-%m-%d"),
        "last_run": "",
        "strategies": {
            name: {
                "cash": INITIAL_CAPITAL,
                "realized_pnl": 0.0,
                "wins": 0,
                "losses": 0,
                "peak_equity": INITIAL_CAPITAL,
                "max_dd_pct": 0.0,
                "errors": 0,
                "positions": {},
            }
            for name in strategy_names
        },
    }


def append_trade_csv(row):
    exists = os.path.exists(TRADES_CSV)
    cols = [
        "exit_date", "strategy", "symbol", "qty", "entry_date",
        "entry_price", "exit_price", "reason", "charges", "net_pnl", "return_pct"
    ]
    with open(TRADES_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if not exists:
            w.writeheader()
        w.writerow(row)


def run_arena():
    strategies = build_exact_strategies()
    state = load_state(list(strategies.keys()))
    now_ist = datetime.now(IST)
    start_dt = datetime.strptime(state["start_date"], "%Y-%m-%d").replace(tzinfo=IST)
    days_elapsed = (now_ist.date() - start_dt.date()).days
    test_finished = days_elapsed >= TEST_DAYS

    tickers = load_tickers()
    market_data = fetch_market_data(tickers)

    market_open_now = (now_ist.weekday() < 5) and (
        (now_ist.hour > 9 or (now_ist.hour == 9 and now_ist.minute >= 15))
        and (now_ist.hour < 15 or (now_ist.hour == 15 and now_ist.minute < 40))
    )

    clean_data = {}
    for sym, df in market_data.items():
        last_dt = pd.Timestamp(df.index[-1]).date()
        closed_df = df.iloc[:-1] if (market_open_now and last_dt == now_ist.date()) else df
        if len(closed_df) >= 120:
            clean_data[sym] = closed_df

    buy_signals = {name: [] for name in strategies}
    sell_signals = {name: set() for name in strategies}

    for sym, df in clean_data.items():
        ltp = float(df["Close"].iloc[-1])
        bar_date = str(pd.Timestamp(df.index[-1]).date())
        for sname, fn in strategies.items():
            try:
                sig = fn(df)
                if sig == 1:
                    buy_signals[sname].append((sym, ltp, bar_date))
                elif sig == -1:
                    sell_signals[sname].add(sym)
            except Exception:
                state["strategies"][sname]["errors"] += 1

    for sname, sdata in state["strategies"].items():
        to_close = []
        for sym, pos in sdata["positions"].items():
            if sym not in clean_data:
                continue
            ltp = float(clean_data[sym]["Close"].iloc[-1])
            reason = None
            if sym in sell_signals.get(sname, set()):
                reason = "REPO_SELL_SIGNAL"
            elif test_finished:
                reason = "14D_CLOSE"

            if reason:
                qty = pos["qty"]
                exit_val = ltp * qty
                exit_fee = exit_val * FEE_ONE_WAY
                total_charges = pos["entry_fee"] + exit_fee
                net_pnl = (exit_val - exit_fee) - (pos["entry_price"] * qty + pos["entry_fee"])
                ret_pct = (net_pnl / (pos["entry_price"] * qty)) * 100.0

                sdata["cash"] += (exit_val - exit_fee)
                sdata["realized_pnl"] += net_pnl
                if net_pnl >= 0:
                    sdata["wins"] += 1
                else:
                    sdata["losses"] += 1

                append_trade_csv({
                    "exit_date": now_ist.strftime("%Y-%m-%d"),
                    "strategy": sname,
                    "symbol": sym,
                    "qty": qty,
                    "entry_date": pos["entry_date"],
                    "entry_price": round(pos["entry_price"], 2),
                    "exit_price": round(ltp, 2),
                    "reason": reason,
                    "charges": round(total_charges, 2),
                    "net_pnl": round(net_pnl, 2),
                    "return_pct": round(ret_pct, 2),
                })
                to_close.append(sym)

        for sym in to_close:
            del sdata["positions"][sym]

        if not test_finished:
            for sym, ltp, bar_date in buy_signals.get(sname, []):
                if len(sdata["positions"]) >= MAX_SLOTS:
                    break
                if sym in sdata["positions"]:
                    continue
                slot_budget = min(INITIAL_CAPITAL / MAX_SLOTS, sdata["cash"] / (1.0 + FEE_ONE_WAY))
                qty = int(slot_budget // ltp)
                if qty <= 0:
                    continue
                cost = qty * ltp
                fee = cost * FEE_ONE_WAY
                if sdata["cash"] < (cost + fee):
                    continue
                sdata["cash"] -= (cost + fee)
                sdata["positions"][sym] = {
                    "qty": qty,
                    "entry_price": round(ltp, 2),
                    "entry_fee": round(fee, 2),
                    "entry_date": bar_date,
                }

        open_val = sum(
            (float(clean_data[sym]["Close"].iloc[-1]) if sym in clean_data else pos["entry_price"]) * pos["qty"]
            for sym, pos in sdata["positions"].items()
        )
        equity = sdata["cash"] + open_val
        sdata["peak_equity"] = max(sdata["peak_equity"], equity)
        dd_pct = ((sdata["peak_equity"] - equity) / max(sdata["peak_equity"], 1.0)) * 100.0
        sdata["max_dd_pct"] = max(sdata["max_dd_pct"], dd_pct)

    state["last_run"] = now_ist.strftime("%Y-%m-%d %H:%M IST")
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)

    report_md, short_msg = build_leaderboard(state, clean_data, days_elapsed, test_finished, len(clean_data))
    with open(LEADERBOARD_MD, "w", encoding="utf-8") as f:
        f.write(report_md)
    send_telegram(short_msg)


def build_leaderboard(state, clean_data, days_elapsed, test_finished, stock_count):
    rows = []
    for sname, sdata in state["strategies"].items():
        open_val, unrealized = 0.0, 0.0
        for sym, pos in sdata["positions"].items():
            ltp = float(clean_data[sym]["Close"].iloc[-1]) if sym in clean_data else pos["entry_price"]
            open_val += ltp * pos["qty"]
            unrealized += (ltp - pos["entry_price"]) * pos["qty"]
        equity = sdata["cash"] + open_val
        ret_pct = ((equity - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100.0
        closed = sdata["wins"] + sdata["losses"]
        win_rate = (sdata["wins"] / closed * 100.0) if closed > 0 else 0.0
        rows.append({
            "name": sname,
            "open": len(sdata["positions"]),
            "closed": closed,
            "win_rate": win_rate,
            "realized": sdata["realized_pnl"],
            "unrealized": unrealized,
            "equity": equity,
            "ret_pct": ret_pct,
            "max_dd": sdata["max_dd_pct"],
        })

    rows.sort(key=lambda r: (r["ret_pct"], -r["max_dd"]), reverse=True)
    status = "COMPLETED (14 Days)" if test_finished else f"LIVE TESTING (Day {days_elapsed + 1} / {TEST_DAYS})"

    lines = [
        "# Exact GitHub Repo Paper Trading Arena (`je-suis-tm/quant-trading`)",
        f"**Status:** `{status}` | **Stocks Scanned:** `{stock_count}` | **Last Run:** `{state['last_run']}`",
        "**Logic Mode:** `100% Unmodified Upstream Repo Signals (No Custom SL/Target)`",
        "",
    ]
    if test_finished and len(rows) >= 2:
        lines.append("## Final Top 2 Winning Repo Strategies")
        lines.append(f"1. **{rows[0]['name']}** — Return: `{rows[0]['ret_pct']:+.2f}%` | Win Rate: `{rows[0]['win_rate']:.1f}%` | Max DD: `{rows[0]['max_dd']:.2f}%`")
        lines.append(f"2. **{rows[1]['name']}** — Return: `{rows[1]['ret_pct']:+.2f}%` | Win Rate: `{rows[1]['win_rate']:.1f}%` | Max DD: `{rows[1]['max_dd']:.2f}%`")
        lines.append("")

    lines.append("| Rank | Exact Repo Strategy | Open | Closed | Win % | Realized (₹) | Unrealized (₹) | Equity (₹) | Return % | Max DD % |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for idx, r in enumerate(rows, 1):
        lines.append(
            f"| {idx} | **{r['name']}** | {r['open']} | {r['closed']} | "
            f"{r['win_rate']:.1f}% | {r['realized']:+,.0f} | {r['unrealized']:+,.0f} | "
            f"{r['equity']:,.0f} | **{r['ret_pct']:+.2f}%** | {r['max_dd']:.2f}% |"
        )

    msg = "\n".join(
        [f"📊 Exact Repo Arena ({status})"]
        + [f"{i}. {r['name']}: {r['ret_pct']:+.2f}% (Open:{r['open']}, Closed:{r['closed']})" for i, r in enumerate(rows[:3], 1)]
    )
    return "\n".join(lines) + "\n", msg


def send_telegram(msg):
    token = os.getenv("TELEGRAM_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": msg},
            timeout=10,
        )
    except Exception:
        pass


if __name__ == "__main__":
    run_arena()
