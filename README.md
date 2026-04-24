# IPL 2026 Live Dashboard

Live IPL match dashboard with in-match win-probability predictions.

## Features

- Live match scraper (Cricbuzz) — scores, wickets, overs, CRR/RRR, batters, bowlers, partnership, recent overs.
- Derived stats — projected innings total, balls remaining, match-level NRR differential.
- **Win probability** — gradient-boosted classifier trained on 239K ball-states from Cricsheet (IPL 2008–2023), 73% held-out accuracy.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Project layout

```
scraper/      Cricbuzz scraper + Flight-payload parser
models/       Win-probability trainer + predictor
dashboard/    Streamlit app
data/         Cricsheet training data (gitignored)
```
