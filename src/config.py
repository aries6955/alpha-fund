from pathlib import Path
import os
import tempfile

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("ALPHA_DATA_DIR", BASE_DIR / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

DUCKDB_PATH = DATA_DIR / "market.duckdb"
SQLITE_PATH = DATA_DIR / "state.sqlite"
DUCKDB_TEMP_DIR = Path(os.getenv("DUCKDB_TEMP_DIR") or (Path(tempfile.gettempdir()) / "duckdb"))
DUCKDB_MEMORY_LIMIT = os.getenv("DUCKDB_MEMORY_LIMIT", "512MB")
DUCKDB_THREADS = int(os.getenv("DUCKDB_THREADS", "1"))

# 17 liquid A-share sector ETFs + 1 5Y Treasury bond proxy (immune to Eastmoney push2 / SW blocking)
SECTOR_ETF_PROXIES: dict[str, tuple[str, str]] = {
    "SEMI_ELEC": ("sh512480", "半导体电子"),
    "AI_COMP": ("sh512720", "计算机AI"),
    "COMM": ("sh515880", "通信"),
    "MEDIA": ("sh512980", "传媒"),
    "PHARMA": ("sh512010", "医药"),
    "CONSUMER": ("sz159928", "消费"),
    "LIQUOR": ("sh512690", "食品饮料"),
    "NEW_ENERGY": ("sh515030", "新能源车"),
    "PV_POWER": ("sh515790", "光伏电力"),
    "MILITARY": ("sh512660", "国防军工"),
    "BROKER": ("sh512880", "非银证券"),
    "BANK": ("sh512800", "银行"),
    "REAL_ESTATE": ("sh512200", "房地产"),
    "NONFERROUS": ("sh512400", "有色金属"),
    "COAL": ("sh515220", "煤炭"),
    "CHEM": ("sh516020", "基础化工"),
    "DIVIDEND": ("sh510880", "红利低波"),
    "BOND_5Y": ("sh511010", "国债代理"),
}
SECTOR_CODES = list(SECTOR_ETF_PROXIES.keys())
BOND_PROXY_CODE = "BOND_5Y"
BENCHMARK_CODE = "sh000300"

# Broad-market & size/style ETFs used ONLY as extra regression basis for Comp3 fitETF_Alpha_Lasso
# (excluded from S7 17-sector breadth thermometer and Guoxin sector crowding).
BROAD_STYLE_ETF_PROXIES: dict[str, tuple[str, str]] = {
    "BROAD_CSI300": ("sh510300", "沪深300ETF"),
    "BROAD_CSI500": ("sh510500", "中证500ETF"),
    "BROAD_CSI1000": ("sh512100", "中证1000ETF"),
    "BROAD_CHINEXT": ("sz159915", "创业板ETF"),
    "BROAD_STAR50": ("sh588000", "科创50ETF"),
}
BROAD_STYLE_CODES = list(BROAD_STYLE_ETF_PROXIES.keys())

# Minimum latest fund AUM (CNY) to avoid illiquid/liquidation-risk mini funds (default: 100M CNY = 1亿元)
MIN_FUND_AUM_CNY = float(os.getenv("MIN_FUND_AUM_CNY", "100000000"))

# 2026 CSRC redemption fee floors (证监会公告〔2025〕22号)
CSRC_2026_ACTIVE_REDEMPTION_TIERS = [
    (7, 0.015),    # < 7 calendar days: >= 1.50%
    (30, 0.010),   # 7-29 calendar days: >= 1.00%
    (180, 0.005),  # 30-179 calendar days: >= 0.50%
]

# LLM API settings (any OpenAI-compatible API: OpenAI, DeepSeek, Qwen/DashScope, OpenRouter, Ollama, vLLM, etc.)
LLM_BASE_URL = (
    os.getenv("LLM_BASE_URL")
    or os.getenv("OPENAI_BASE_URL")
    or "https://api.deepseek.com"
)
LLM_API_KEY = (
    os.getenv("LLM_API_KEY")
    or os.getenv("OPENAI_API_KEY")
    or os.getenv("DEEPSEEK_API_KEY")
    or ""
)
LLM_FAST_MODEL = (
    os.getenv("LLM_FAST_MODEL")
    or os.getenv("LLM_MODEL")
    or os.getenv("OPENAI_MODEL")
    or "deepseek-chat"
)
LLM_REASONING_MODEL = (
    os.getenv("LLM_REASONING_MODEL")
    or os.getenv("LLM_MODEL")
    or os.getenv("OPENAI_MODEL")
    or ("deepseek-reasoner" if "deepseek" in LLM_BASE_URL.lower() else LLM_FAST_MODEL)
)
LLM_TIMEOUT_SEC = float(os.getenv("LLM_TIMEOUT_SEC", "35"))
LLM_MAX_DAILY_REPORT_AUDITS = int(os.getenv("LLM_MAX_DAILY_REPORT_AUDITS", "15"))
LLM_MAX_DAILY_EVENT_AUDITS = int(os.getenv("LLM_MAX_DAILY_EVENT_AUDITS", "25"))
WEBHOOK_URL = os.getenv("WEBHOOK_URL", "")

# Web admin protection for /system & mutating API endpoints (public deployment safety)
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")
ADMIN_SESSION_SECRET = os.getenv("ADMIN_SESSION_SECRET", "")
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "0") == "1"


class PipelineCancelled(Exception):
    """Raised cooperatively when the user force-stops a running sync / recommendation job."""
