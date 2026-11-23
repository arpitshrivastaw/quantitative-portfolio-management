"""Project configuration: paths, universe, model settings."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
for d in (FIGURES_DIR, TABLES_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Market settings
# ---------------------------------------------------------------------------
PRICES_CSV = DATA_DIR / "nifty_prices.csv"
UNIVERSE_CSV = DATA_DIR / "nifty_universe.csv"
INDEX_TICKER = "^NSEI"          # treated as the Market Portfolio proxy (Ch. 5)

# Annualisation: NSE trading days
TRADING_DAYS = 252

# Risk-free rate: average Indian 91-day T-bill yield over the sample period,
# used as a constant for the CML / tangent portfolio / Sharpe computations.
RISK_FREE_RATE = 0.0650

# Portfolio optimisation grid (target expected returns, annualised)
MU_GRID_MIN, MU_GRID_MAX, MU_GRID_POINTS = 0.0, 0.40, 81

# Risk measures (Ch. 7)
VAR_ALPHAS = [0.95, 0.99]
MC_SIMS = 50_000
MC_SEED = 42

# PCA / factor models (Ch. 8-9)
N_PCA_FACTORS = 5

# Chart palette (Paul Tol, low saturation)
COLORS = {
    "primary": "#1F2937",
    "accent": "#0077BB",
    "accent2": "#EE7733",
    "accent3": "#009988",
    "accent4": "#CC3311",
    "gray": "#9CA3AF",
    "grid": "#E5E7EB",
}
FIG_KW = dict(dpi=200, facecolor="white")
