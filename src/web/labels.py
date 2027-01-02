"""Plain-Chinese labels, beginner-friendly explanations, and visual score helpers for the Web UI."""
from __future__ import annotations

from src.config import SECTOR_ETF_PROXIES

SECTOR_LABELS: dict[str, str] = {code: name for code, (_, name) in SECTOR_ETF_PROXIES.items()}
SECTOR_LABELS["UNKNOWN"] = "均衡配置"

VETO_LABELS: dict[str, tuple[str, str]] = {
    "SKIP_TOP5_PCT": (
        "近期涨太猛（防追高）",
        "该基金综合得分排在全市场最前 5%。历史数据显示短期冲得最猛的冠军基金后续更容易回调，系统主动跳过它，从更稳健的 5%–20% 区间挑选。",
    ),
    "CAP_LIMIT": (
        "限制大额申购（防过热）",
        "近 40 天内基金发布过限购公告。历史统计显示，热门基金开始限购后 20 个交易日往往明显跑输同类，因此系统将其拦截。",
    ),
    "SELF_BUY": (
        "基金公司自购（历史偏弱）",
        "近 60 天内基金公司公告动用固有资金自购。历史统计显示此类公告后 40 个交易日平均表现偏弱，因此系统主动回避。",
    ),
    "GUOXIN_CROWD": (
        "行业过于拥挤（防见顶）",
        "该基金近期走势最贴近的行业板块已触发多项过热拥挤指标，短期回调概率高，系统暂停将其作为新推荐。",
    ),
    "LLM_REPORT_VETO": (
        "季报发现风险",
        "系统对最新季度报告做结构化排雷时，检测到风格大幅漂移、基金经理变更或其他风控警示。",
    ),
    "EVENT_LLM_RISK": (
        "公告检出重大风险",
        "系统对近期公告正文进行语义二审时，确认存在基金经理离任变更、清盘预警或巨额赎回等重大风险。",
    ),
    "EVENT_UNVERIFIED": (
        "公告未能核验（保守回避）",
        "抓取该基金近期公告时接口失败，无法确认是否存在限购或自购事件。为避免否决门静默失效，系统本次保守地不推荐它。",
    ),
    "MINI_FUND_AUM": (
        "规模过小（防清盘）",
        "基金最新资产规模低于 1 亿元，存在流动性偏弱或触发清盘预警线的风险，系统自动回避。",
    ),
}

ALERT_LABELS: dict[str, tuple[str, str]] = {
    "RED": ("重点警惕", "出现明确的过热或基本面风险信号，建议重点关注是否考虑止盈或赎回（请结合自身持有天数与赎回费自主决定）。"),
    "YELLOW": ("建议留意", "短期排名或整体市场温度偏弱，暂未出现明确踩雷信号，建议持续关注后续变化。"),
    "GREEN": ("状态良好", "未触发任何风险预警，当前可正常关注跟踪。"),
}

ALERT_CODE_LABELS: dict[str, str] = {
    "ALERT_CAP_LIMIT": "红灯·限购反转",
    "ALERT_SELF_BUY": "红灯·自购反转",
    "ALERT_CROWDING": "红灯·板块拥挤见顶",
    "ALERT_LLM_RISK": "红灯·季报基本面异动",
    "ALERT_EVENT_RISK": "红灯·重大风险公告",
    "ALERT_NAV_MISSING": "红灯·净值断更",
    "ALERT_POOL_EXIT": "黄灯·掉出合格池",
    "ALERT_RANK_DECAY": "黄灯·排名衰减",
    "ALERT_MARKET_WEAK": "黄灯·大盘温度转弱",
}

REGIME_LABELS: dict[str, dict[str, str]] = {
    "OFFENSIVE": {
        "title": "市场整体偏暖（积极窗口）",
        "badge_class": "badge-green",
        "advice": "多数行业处于中期上涨趋势，市场环境相对友好，但仍建议分散留意、避免盲目追高。",
    },
    "BREAKOUT_UNLOCK": {
        "title": "出现放量企稳信号（观察窗口）",
        "badge_class": "badge-blue",
        "advice": "沪深 300 近期出现放量明显上涨，市场情绪可能正在拐点修复，可持续观察后续持续性。",
    },
    "DEFENSIVE": {
        "title": "市场整体偏冷（震荡防守期）",
        "badge_class": "badge-yellow",
        "advice": "多数行业还在中期均线下方震荡。系统每天仍会挑选相对更抗跌、选股更稳的 3 只基金，但大盘偏冷时请更留意波动与持有时间。",
    },
}


def sector_zh(code: str | None) -> str:
    if not code:
        return "均衡配置"
    return SECTOR_LABELS.get(code, code)


def veto_zh(code: str) -> tuple[str, str]:
    return VETO_LABELS.get(code, (code, "命中系统风控过滤规则。"))


def score_bar_meta(z: float) -> dict[str, object]:
    """Convert a factor Z-score (-2.5..+2.5) into a beginner-friendly 0..100 progress bar and word rating."""
    pct = max(6, min(100, int(round((float(z) + 2.5) / 5.0 * 100))))
    if z >= 1.2:
        word, tone = "非常强", "good"
    elif z >= 0.4:
        word, tone = "较好", "good"
    elif z >= -0.3:
        word, tone = "中等", "mid"
    else:
        word, tone = "偏弱", "weak"
    return {"pct": pct, "word": word, "tone": tone, "raw": round(float(z), 2)}


def comp3_grade(score: float) -> str:
    if score >= 1.0:
        return "优秀"
    if score >= 0.5:
        return "良好"
    if score >= 0.0:
        return "中上"
    return "一般"


def build_rec_plain_reason(z_fit: float, z_peer: float, z_dd: float) -> str:
    strengths: list[str] = []
    if z_fit >= 0.4:
        strengths.append("不靠大盘行情也能独立赚超额")
    if z_peer >= 0.4:
        strengths.append("长期跑赢同类风格基金")
    if z_dd >= 0.4:
        strengths.append("下跌时更抗跌、修复更快")
    if not strengths:
        return "各项表现相对均衡，在当前剔除过热与踩雷基金后综合排名靠前。"
    return "综合亮点：" + "，且".join(strengths) + "。"
