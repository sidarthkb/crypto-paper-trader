# ARIA — AI Crypto Trading Agent

Paper trades BTC + ETH using Llama 3.1 8B via Groq. Runs every 10 minutes indefinitely.
Zero real money. Logs every decision with reasoning.

---

## Setup (5 minutes)

### 1. Get Groq API Key
- Go to https://console.groq.com
- Sign up → API Keys → Create key
- Copy it

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set your API key
**Mac/Linux:**
```bash
export GROQ_API_KEY=your_key_here
```

**Windows:**
```cmd
set GROQ_API_KEY=your_key_here
```


### 4. Run the agent
```bash
python agent.py
```

That's it. It will start trading immediately and log everything to `trades.json`.

---

## Watch it live

Open `dashboard.html` in your browser.
Drop the `trades.json` file onto the dashboard to see:
- Portfolio value + P&L
- Current holdings + RSI signals
- Agent's last decision + reasoning
- Full trade log
- P&L chart over time

Refresh anytime by re-dropping the file.

---

## File structure
```
crypto_agent/
├── agent.py          # The trading agent (run this)
├── dashboard.html    # Visual dashboard (open in browser)
├── requirements.txt  # Dependencies
├── README.md         # This file
└── trades.json       # Auto-generated when agent runs
```

---

## Config (top of agent.py)
| Variable | Default | Description |
|---|---|---|
| `STARTING_CASH` | $10,000 | Paper money to start with |
| `TRADE_FRACTION` | 0.20 | Max 20% of portfolio per trade |
| `INTERVAL_SECONDS` | 600 | 10 minutes between decisions |
| `MODEL` | llama-3.1-8b-instant | Groq model to use |

---

## What the agent sees each cycle
- Live BTC + ETH prices (via CoinGecko, free)
- 24h price change %
- RSI (calculated from price history)
- Current holdings + cash balance
- Portfolio allocation breakdown

## What gets logged per cycle
- Timestamp
- All market data
- Agent decision (BUY/SELL/HOLD) per asset
- Agent reasoning (one sentence per asset)
- Agent's overall market read
- Actual trades executed
- Full portfolio snapshot + P&L

---

## Stop the agent
`Ctrl+C` — state saves automatically before shutdown.
