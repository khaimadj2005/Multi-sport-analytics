# Multi-Sport Prop Engine — Numbers × Human

**Live App:** https://multi-sport-analytics.onrender.com  
**Interactive API Docs:** https://multi-sport-analytics.onrender.com/docs

A full-stack sports analytics and player prop modeling application for **NBA**, **NFL**, and **UFC**. Built to bridge the gap between quantitative machine learning projections and qualitative human scouting ("eye-test") context—surfacing divergence alerts whenever historical numbers and real-world conditions (weather, injuries, lineup changes, cage rust) disagree.

---

## Key Features

### NBA & NFL Prop Engine
* **Walk-Forward Ridge Regression (`engines/prop_model.py`):** Trains a time-ordered `StandardScaler` + `Ridge` pipeline on strictly lagged rolling features (`L3`, `L5`, `L10`, expanding season baseline, minutes/opportunities, home/away splits, and short-rest/B2B indicators) to prevent look-ahead data leakage. Outputs out-of-sample MAE vs. a naive baseline, residual $\sigma$, top feature drivers, and calibrated `MORE` / `LESS` probabilities.
* **Separated Human Scouting Analyzer (`engines/scouting_analyzer.py`):** Evaluates free-text scouting notes (e.g., *"heavy winds 20 mph"*, *"over his prop last 6 games"*, *"minutes restriction"*) and contextual tags completely independently from the ML model, then generates a **Numbers vs. Human Grade (`A+` to `D / CAUTION`)** with explicit divergence, regression, and conflict warnings.
* **Live Sportsbook Odds & No-Vig Fair Probabilities (`providers/odds_provider.py`):** Integrates The Odds API (`us` and `us_dfs` regions) to pull live lines and American odds across PrizePicks, Underdog, DraftKings, FanDuel, and BetMGM. Uses team-filtered lookups and 25-minute disk/memory caching to minimize API credit consumption and derives sharp no-vig implied probabilities.
* **Active Slate Browser & Multi-Season H2H History:** Pulls daily active NBA and NFL slates from ESPN, lists players with active sportsbook props, and displays multi-season **Player vs. Team** matchup tables across all 32 NFL teams and 30 NBA teams.

### UFC Matchup Grader
* **Live ESPN MMA Pipeline (`providers/ufc_provider.py`):** Fetches upcoming UFC cards, scheduled bouts, full-roster fighter search, headshots, country flags, career Tale of the Tape metrics (`Height`, `Weight`, `Age`, `Reach`, `Stance`, `SLpM`, `Str Acc`, `TD Avg`, `TD Acc`, `Sub Avg`), and completed fight logs in parallel via `ThreadPoolExecutor`.
* **Logistic Differential & Ring-Rust Grader (`engines/ufc_matchup.py`):** Scores pure statistical win probabilities separately from cage-inactivity penalties, post-35 aging curves, and dual-fighter tape scouting notes/tags, assigning a matchup grade (`A+ STRONG EDGE`, `SPLIT — CAUTION`, `C / TOSS-UP`) and projected significant strike totals.

---

## Project Structure

```text
├── app.py                        # FastAPI server & REST API endpoints
├── index.html                    # Responsive single-page dashboard (HTML/CSS/JS)
├── requirements.txt              # Python dependencies
├── providers/
│   ├── nba_provider.py           # Live ESPN Web v3 NBA box scores & 3-season H2H logs
│   ├── nfl_provider.py           # Live ESPN Web v3 NFL box scores & 6-season H2H logs
│   ├── ufc_provider.py           # Parallel ESPN MMA cards, roster search & bout logs
│   └── odds_provider.py          # Team-filtered live sportsbook odds & no-vig calculator
└── engines/
    ├── prop_model.py             # Walk-forward Ridge Regression prop projection engine
    ├── scouting_analyzer.py      # Qualitative NLP/rule-based scouting analyzer & grader
    ├── ufc_matchup.py            # Logistic differential UFC matchup & ring-rust grader
    └── probability_blend.py      # Numbers × Human probability blending & divergence logic
```

---

## Tech Stack

* **Backend & API:** Python, FastAPI, Uvicorn, Pydantic
* **Machine Learning & Data:** Scikit-learn, Pandas, NumPy
* **Data Pipelines:** Requests (`ThreadPoolExecutor` parallel fetching), BeautifulSoup4, ESPN Public APIs, The Odds API
* **Frontend:** Vanilla HTML5, CSS3, JavaScript (interactive SVG/CSS prop charts, localStorage note persistence)
* **Deployment:** Render Web Service (CI/CD auto-deploy from GitHub)

---

## Core API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/{sport}/active-board` | Fetches today's active NBA/NFL games and linked sportsbook events |
| `GET` | `/api/{sport}/search?q=...` | Live player search across NBA or NFL |
| `GET` | `/api/{sport}/player/{id}/gamelog` | Multi-season EST-adjusted box scores and player metadata |
| `GET` | `/api/{sport}/player/{id}/predict` | Walk-forward Ridge projection + live sportsbook lines & no-vig odds |
| `POST` | `/api/analyze-scouting` | Independent qualitative analysis of scouting notes, tags & caution grades |
| `GET` | `/api/ufc/catalog` | Upcoming UFC cards and scheduled bouts |
| `GET` | `/api/ufc/matchup` | Live Tale of the Tape, bout logs & Numbers vs. Human matchup grade |

---

## Running Locally

1. **Clone the repository and install dependencies:**
   ```bash
   git clone [https://github.com/khaimadj2005/multi-sport-analytics.git](https://github.com/khaimadj2005/multi-sport-analytics.git)
   cd multi-sport-analytics
   pip install -r requirements.txt
   ```

2. **Configure your environment variable (optional for live sportsbook odds):**
   Create a `.env` file in the root directory (excluded from Git via `.gitignore`):
   ```env
   ODDS_API_KEY=your_the_odds_api_key_here
   ```
   *(The app runs with live ESPN stats even without an API key; adding a free key from [The Odds API](https://the-odds-api.com) unlocks live PrizePicks, DraftKings, FanDuel, and BetMGM prop lines.)*

3. **Start the server:**
   ```bash
   uvicorn app:app --reload --host 0.0.0.0 --port 8000
   ```
   Open `http://localhost:8000` in your browser.

---

*Built for analytical research and educational purposes.*
<img width="1125" height="625" alt="image" src="https://github.com/user-attachments/assets/9d51998b-5400-4efb-9631-be006d9823d3" />
<img width="1064" height="622" alt="image" src="https://github.com/user-attachments/assets/9a3ee23a-5354-45da-b6ac-d36ac34dbb8f" />
<img width="1008" height="258" alt="image" src="https://github.com/user-attachments/assets/99884206-2e74-4885-bd55-6368f87027e2" />



