"""
AI Crypto Trading Agent
Uses Groq (Llama 3.1 8B) to make paper trading decisions on BTC + ETH
Runs every 10 minutes, logs all decisions with reasoning
"""

import os
import json
import time
import requests
from datetime import datetime, timezone
from groq import Groq

# ─── CONFIG ───────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
STARTING_CASH = 10000.0          # Paper money in USD
TRADE_FRACTION = 0.20            # Max 20% of portfolio per trade
INTERVAL_SECONDS = 600           # 10 minutes
LOG_FILE = "trades.json"
MODEL = "llama-3.1-8b-instant"
SYMBOLS = ["BTC", "ETH"]
# ──────────────────────────────────────────────────────────────────────────────


def get_prices() -> dict:
    """Fetch current BTC and ETH prices from CoinGecko (free, no key needed)."""
    url = "https://api.coingecko.com/api/v3/simple/price"
    params = {
        "ids": "bitcoin,ethereum",
        "vs_currencies": "usd",
        "include_24hr_change": "true",
        "include_24hr_vol": "true",
    }
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        return {
            "BTC": {
                "price": data["bitcoin"]["usd"],
                "change_24h": data["bitcoin"]["usd_24h_change"],
                "vol_24h": data["bitcoin"].get("usd_24h_vol", 0),
            },
            "ETH": {
                "price": data["ethereum"]["usd"],
                "change_24h": data["ethereum"]["usd_24h_change"],
                "vol_24h": data["ethereum"].get("usd_24h_vol", 0),
            },
        }
    except Exception as e:
        print(f"[ERROR] Failed to fetch prices: {e}")
        return None


def get_rsi_signal(symbol: str, prices_history: list) -> float:
    """Simple RSI calculation from recent price history (14 periods)."""
    if len(prices_history) < 15:
        return 50.0  # Neutral if not enough data
    deltas = [prices_history[i] - prices_history[i - 1] for i in range(1, len(prices_history))]
    gains = [d for d in deltas if d > 0]
    losses = [-d for d in deltas if d < 0]
    avg_gain = sum(gains[-14:]) / 14 if gains else 0
    avg_loss = sum(losses[-14:]) / 14 if losses else 0.0001
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def load_state() -> dict:
    """Load portfolio state from disk."""
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as f:
            return json.load(f)
    return {
        "cash": STARTING_CASH,
        "holdings": {"BTC": 0.0, "ETH": 0.0},
        "trades": [],
        "price_history": {"BTC": [], "ETH": []},
        "started_at": datetime.now(timezone.utc).isoformat(),
    }


def save_state(state: dict):
    """Persist portfolio state to disk."""
    with open(LOG_FILE, "w") as f:
        json.dump(state, f, indent=2)


def portfolio_value(state: dict, prices: dict) -> float:
    """Total portfolio value in USD."""
    val = state["cash"]
    for sym in SYMBOLS:
        val += state["holdings"][sym] * prices[sym]["price"]
    return val


def ask_agent(state: dict, prices: dict) -> dict:
    """Ask Groq LLM for trading decisions."""
    client = Groq(api_key=GROQ_API_KEY)

    # Build RSI signals
    rsi = {}
    for sym in SYMBOLS:
        history = state["price_history"][sym]
        rsi[sym] = get_rsi_signal(sym, history)

    total_value = portfolio_value(state, prices)
    btc_value = state["holdings"]["BTC"] * prices["BTC"]["price"]
    eth_value = state["holdings"]["ETH"] * prices["ETH"]["price"]

    prompt = f"""You are a crypto trading agent managing a paper portfolio. Analyze the market data and decide what to do.

PORTFOLIO STATUS:
- Total Value: ${total_value:,.2f}
- Cash: ${state['cash']:,.2f} ({(state['cash']/total_value*100):.1f}%)
- BTC Holdings: {state['holdings']['BTC']:.6f} BTC (${btc_value:,.2f})
- ETH Holdings: {state['holdings']['ETH']:.6f} ETH (${eth_value:,.2f})

MARKET DATA (right now):
- BTC Price: ${prices['BTC']['price']:,.2f} | 24h Change: {prices['BTC']['change_24h']:+.2f}% | RSI: {rsi['BTC']:.1f}
- ETH Price: ${prices['ETH']['price']:,.2f} | 24h Change: {prices['ETH']['change_24h']:+.2f}% | RSI: {rsi['ETH']:.1f}

RSI GUIDE: <30 = oversold (potential buy), >70 = overbought (potential sell), 30-70 = neutral

RULES:
- Max trade size: {TRADE_FRACTION*100:.0f}% of total portfolio value per trade
- You can only buy with available cash
- You can only sell what you hold
- You must choose one action per asset: BUY, SELL, or HOLD

Respond ONLY with a valid JSON object, no markdown, no explanation outside the JSON:
{{
  "BTC": {{
    "action": "BUY" | "SELL" | "HOLD",
    "amount_usd": <number, 0 if HOLD>,
    "reasoning": "<one sentence why>"
  }},
  "ETH": {{
    "action": "BUY" | "SELL" | "HOLD",
    "amount_usd": <number, 0 if HOLD>,
    "reasoning": "<one sentence why>"
  }},
  "market_summary": "<one sentence overall market read>"
}}"""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=500,
        )
        raw = response.choices[0].message.content.strip()
        # Strip markdown fences if model adds them
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw), rsi
    except Exception as e:
        print(f"[ERROR] Agent call failed: {e}")
        return None, rsi


def execute_trades(state: dict, decisions: dict, prices: dict) -> list:
    """Execute agent decisions against paper portfolio."""
    executed = []
    total_val = portfolio_value(state, prices)
    max_trade = total_val * TRADE_FRACTION

    for sym in SYMBOLS:
        dec = decisions.get(sym, {})
        action = dec.get("action", "HOLD").upper()
        amount_usd = min(float(dec.get("amount_usd", 0)), max_trade)

        if action == "BUY" and amount_usd > 0:
            amount_usd = min(amount_usd, state["cash"])
            if amount_usd < 1:
                continue
            coins = amount_usd / prices[sym]["price"]
            state["cash"] -= amount_usd
            state["holdings"][sym] += coins
            executed.append({
                "action": "BUY",
                "symbol": sym,
                "amount_usd": amount_usd,
                "coins": coins,
                "price": prices[sym]["price"],
            })

        elif action == "SELL" and amount_usd > 0:
            coins_to_sell = amount_usd / prices[sym]["price"]
            coins_to_sell = min(coins_to_sell, state["holdings"][sym])
            if coins_to_sell < 1e-8:
                continue
            usd_received = coins_to_sell * prices[sym]["price"]
            state["holdings"][sym] -= coins_to_sell
            state["cash"] += usd_received
            executed.append({
                "action": "SELL",
                "symbol": sym,
                "amount_usd": usd_received,
                "coins": coins_to_sell,
                "price": prices[sym]["price"],
            })

    return executed


def run_cycle(state: dict) -> dict:
    """Run one full agent cycle."""
    now = datetime.now(timezone.utc).isoformat()
    print(f"\n[{now}] Running cycle...")

    # 1. Fetch prices
    prices = get_prices()
    if not prices:
        print("[SKIP] Could not fetch prices.")
        return state

    # 2. Update price history (keep last 50 candles for RSI)
    for sym in SYMBOLS:
        state["price_history"][sym].append(prices[sym]["price"])
        state["price_history"][sym] = state["price_history"][sym][-50:]

    # 3. Ask agent
    decisions, rsi = ask_agent(state, prices)
    if not decisions:
        print("[SKIP] Agent returned no decision.")
        return state

    # 4. Execute
    executed = execute_trades(state, decisions, prices)

    # 5. Log
    total_val = portfolio_value(state, prices)
    pnl = total_val - STARTING_CASH
    pnl_pct = (pnl / STARTING_CASH) * 100

    log_entry = {
        "timestamp": now,
        "prices": prices,
        "rsi": rsi,
        "decisions": decisions,
        "executed": executed,
        "portfolio": {
            "cash": state["cash"],
            "btc": state["holdings"]["BTC"],
            "eth": state["holdings"]["ETH"],
            "total_value": total_val,
            "pnl_usd": pnl,
            "pnl_pct": pnl_pct,
        },
        "market_summary": decisions.get("market_summary", ""),
    }

    state["trades"].append(log_entry)

    # Print summary
    print(f"  BTC: ${prices['BTC']['price']:,.0f} | ETH: ${prices['ETH']['price']:,.0f}")
    print(f"  Agent: BTC={decisions['BTC']['action']} | ETH={decisions['ETH']['action']}")
    if executed:
        for t in executed:
            print(f"  EXECUTED: {t['action']} ${t['amount_usd']:.2f} of {t['symbol']}")
    print(f"  Portfolio: ${total_val:,.2f} | P&L: {pnl_pct:+.2f}%")

    return state


def main():
    print("=" * 60)
    print("  AI CRYPTO TRADING AGENT")
    print(f"  Starting capital: ${STARTING_CASH:,.0f}")
    print(f"  Assets: BTC + ETH")
    print(f"  Interval: every {INTERVAL_SECONDS // 60} minutes")
    print(f"  Model: {MODEL} via Groq")
    print("=" * 60)

    state = load_state()

    while True:
        try:
            state = run_cycle(state)
            save_state(state)
        except KeyboardInterrupt:
            print("\n[STOPPED] Agent shut down.")
            save_state(state)
            break
        except Exception as e:
            print(f"[ERROR] Unexpected: {e}")

        print(f"  Sleeping {INTERVAL_SECONDS // 60} min...")
        time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
