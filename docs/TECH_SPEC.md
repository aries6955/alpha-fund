# TECH_SPEC.md — `alpha-fund-engine` v2.0 技术规格说明书

## 1. 系统总体架构

`alpha-fund-engine` v2.0 是一个**在线轻量执行 + 离线受控进化**的 A 股纯主动权益基金推荐与反转预警系统，不包含任何交易下单、账户持仓核算或仓位配比指令。

### 1.1 模块拓扑

| 模块路径 | 核心职责 | 运行位置 |
| :--- | :--- | :--- |
| `src/data/` | 免费直连 HTTP 增量采集（`direct_fetcher.py`：`pingzhongdata`、`JJGG`、`fund_purchase_em`、新浪 ETF/沪深300）与 A 股交易日历缓存（`calendar.py`） | VPS 盘后调度容器 |
| `src/quant/universe.py` | 开放式主动权益初筛 + 因果滚动 `242d vol >= 12%` 伪债基清洗 | VPS 盘后调度容器 |
| `src/quant/comp3.py` | `Comp3` 三因子（`Peer_Rep_Resid`、`fitETF_Alpha_Lasso`、`Inv_DD_Area`）截面打分与加权合成 | VPS 盘后调度容器 |
| `src/quant/thermometer.py` | `S7` 市场温度计（`Breadth_60` 滞后双阈值 `[0.30, 0.40]` + 沪深 300 放量突破），仅作环境参考 | VPS 盘后调度容器 |
| `src/quant/crowding.py` | 国信 4 指标行业拥挤度计算 | VPS 盘后调度容器 |
| `src/quant/veto_and_alerts.py` | 四道实证硬否决门（Skip Top-5%、限购、自购、国信拥挤度）+ 已推基金反转/赎回预警引擎 | VPS 盘后调度容器 |
| `src/llm/report_auditor.py` | Stage-1 严格 JSON Schema 季报 PDF 抽取（正向语义、盈利投资者占比、风格漂移、经理变更 + 原文引用） | VPS 季报窗口 |
| `src/notify/webhook.py` | 可选 Webhook 通知卡片推送（飞书等） | VPS 盘后调度容器 |
| `src/pipeline/daily_run.py` | 每日收盘后一键编排：清洗 → 打分 → 精准公告抓取 → 否决 → 产出 Top-3 推荐 → 刷新跟踪池与预警 | VPS 盘后调度容器 |
| `src/pipeline/scheduler.py` | 纯标准库每日交易日盘前定时调度守护进程（`Asia/Shanghai 08:15`，非交易日自动跳过） | VPS 常驻调度容器 |
| `src/web/` | 轻量 `FastAPI + Jinja2 + AmberFund CSS + ECharts` 浅色侧边栏工作台（`app.py`、`api.py`、`auth.py`、`jobs.py`、`labels.py`、`schemas.py`），`< 150MB` RSS；`/system` 及全部写接口启用管理员密码鉴权 | VPS 常驻 Web 容器 |
| `src/evolution/` | Layer 4 离线慢进化（`slow_evolve.py`、`gates.py`）与人工闭环复盘体检（`ai_reviewer.py`，反事实避雷检验 + 因子 Rank IC + 规则/AI 双模式建议） | 本地 PC / Web 控制中心 |

---

## 2. 核心算法与信号规格

### 2.1 Layer 0：高纯度主动权益池清洗

1. 类别白名单：`普通股票型`、`偏股混合型`、`灵活配置型`。
2. 名称黑名单过滤：`货币`、`债`、`定开`、`定期`、`FOF`、`QDII`、`理财`、`指数`、`ETF`、`联接`、`同业存单`、`持有`，并剔除末尾为 `B/C/D/E/F/H/I/O/X/Y` 的非主份额代码（保留 `A/B` 合并主份额），按规范化基金主名去重。
3. **伪债基因果清洗门**：对每只候选基金计算截至 `T` 日的滚动 242 交易日年化波动率 $\sigma_{242} = \text{std}(r_{T-241:T}) \times \sqrt{242}$，仅保留 $\sigma_{242} \ge 12\%$ 的高仓位权益基金（历史实证剔除约 22% 伪债基灵活配置产品）。

### 2.2 Layer 1：`S7` 市场温度计（仅作环境标签，绝不停推）

* **输入指标**：17 个 A 股核心行业指数的 60 日均线宽度 `Breadth_60`；沪深 300 单日涨幅 `r_bm` 与 20 日成交量比 `vol_ratio`。
* **状态转移规则（日度无相位偏差）**：
  * `DEFENSIVE -> OFFENSIVE`：满足 `Breadth_60 >= 0.40`，或触发**放量突破解锁**（`r_bm >= +2.5%` 且 `vol_ratio >= 1.50`，锁定 20 交易日 `BREAKOUT_UNLOCK` 观察窗）。
  * `OFFENSIVE -> DEFENSIVE`：不在解锁窗内且 `Breadth_60 < 0.30`。
* **展示语义**：前端顶部以状态徽章呈现（`进攻窗口` / `放量拐点解锁` / `防御震荡`），绝不抑制每日推荐生成。

### 2.3 Layer 2：`Comp3` 低换手三因子打分引擎

在当日通过 `vol >= 12%` 清洗的有效基金池中，计算三个 242 交易日窗口因子并在截面做去极值（`[-3, +3]`）Z-Score 标准化：

1. **同类复制残差（`Peer_Rep_Resid`）**：计算基金与池内其他基金 242 日收益相关系数，剔除相关系数 `> 0.96` 的同经理/克隆孪生基后取最相似的 5 只同类基金做非负 NNLS 回归 $r_i = \alpha_i + \sum_{k=1}^{5} \beta_{ik} r_k + \epsilon_i$，取年化截距 $242 \times \alpha_i$。
2. **ETF 拟合纯 Alpha（`fitETF_Alpha_Lasso`）**：用 17 只行业 ETF + 5 只宽基风格 ETF（沪深300/中证500/中证1000/创业板/科创50）做非负 LASSO 回归（`alpha=2.5e-5, positive=True`），选取系数 `> 0.03` 且最多 4 只 ETF 做 OLS 重拟合，取年化截距 $242 \times \alpha_i$。
3. **反向时间加权回撤面积（`Inv_DD_Area`）**：计算 242 日累计净值水下回撤曲线的指数衰减加权均值（半衰期 90 交易日）并与当前水下回撤深度按 `75% / 25%` 合成，取负值，防止“前稳后崩”基金获得虚高抗跌分。

**合成得分**：
$$\text{Comp3}_i = w_1 Z(\text{fitETF})_i + w_2 Z(\text{PeerResid})_i + w_3 Z(\text{InvDDA})_i$$
其中权重 $(w_1, w_2, w_3)$ 来自 `evolution_versions` 当前激活版本（初始等权 `[0.333, 0.333, 0.334]`，离线季度进化在 `[0.20, 0.50]` 边界内动态更新）。

### 2.4 Layer 3：四道实证硬否决门 + LLM 季报结构化排雷

按 `Comp3` 降序排列后，依次执行：

1. **冠军魔咒截断（`SKIP_TOP5_PCT`）**：直接跳过得分最高的 `max(1, floor(5% * N))` 只过热基金，从 `5%–20%` 次优稳健区开始遴选。
2. **限购硬否决（`CAP_LIMIT`）**：近 40 自然日内 `JJGG` 公告含 `暂停大额申购` / `限制大额申购` / `调整大额申购`（且不含 `恢复`），拦截并记入 `veto_audit_log`。
3. **自购硬否决（`SELF_BUY`）**：近 60 自然日内 `JJGG` 公告含 `固有资金` / `自购` / `运用固有资金`，拦截并记入 `veto_audit_log`。
4. **国信 4 指标拥挤度否决（`GUOXIN_CROWD`）**：按近 60 交易日最大相关性将基金映射到主风格行业指数；若该行业当日触发国信 4 指标拥挤度极值（换手、波动、乖离、动量综合过热），拦截该基金作为新推标的。
5. **迷你基金规模底线（`MINI_FUND_AUM`）**：从 `pingzhongdata` 同步最新资产规模 `latest_aum_cny`，拦截 `< 1 亿元` 的迷你清盘边缘基金（未知规模时保守放行待同步补齐）。
6. **LLM 季报排雷（`LLM_REPORT_VETO`）**：在所有廉价确定性否决门之后，仅对通过初筛的前 15 只候选与跟踪基金执行季报 PDF 审计（支持标点归一化匹配、失败重试 1 次及 Top-3 漏审保底补审），按严格 JSON Schema 输出：

```json
{
  "fund_code": "000001",
  "report_period": "2026Q3",
  "pos_tone_score": 0.72,
  "profitable_investor_ratio": 0.61,
  "stock_turnover_pct": 185.0,
  "style_drift_risk": "LOW",
  "manager_change_risk": false,
  "veto_recommended": false,
  "summary_zh": "基金经理维持中游制造核心配置，陈述偏积极，未见显著漂移。",
  "evidence_quotes": [
    "本报告期内组合保持较高权益仓位，重点聚焦具备全球竞争力的电力设备与自动化龙头。"
  ]
}
```

校验硬规则：若 `evidence_quotes` 为空，该次抽取视为无效并回退人工复核；若 `style_drift_risk == "HIGH"` 或 `manager_change_risk == true` 或 `veto_recommended == true`，触发硬否决并写入预警原因。

最终从通过全部否决门的候选中优先挑选**站上半年线（`NAV >= MA120`，右侧企稳）**、抗跌稳健（`z_inv_dda >= 0`）且主风格板块分散（单板块最多 1 只）的前 3 名输出；若极端熊市候选不足，按层级自动回退补齐以保证全年 0 天失声，并为未站上半年线的基金显式标注「逆风观察」。**Rank 1 为“今日首推（PRIMARY）”**，**Rank 2–3 为“并列核心备选（BACKUP）”**。

### 2.5 已推基金跟踪与五类反转/赎回预警引擎

凡进入过每日 Top-3 推荐的基金，自动进入 `tracked_funds` 表（状态 `ACTIVE`），每日盘后执行 5 项反转扫描：

| 预警代码 | 级别 | 触发条件 | 业务解读与用户提示 |
| :--- | :--- | :--- | :--- |
| `ALERT_CAP_LIMIT` | `RED`（高优赎回预警） | 跟踪基金近 40 日出现限购公告 | 实证限购后 20 日平均跑输同类 `-5.48%`，提示阶段过热/止盈 |
| `ALERT_SELF_BUY` | `RED`（高优赎回预警） | 跟踪基金近 60 日出现自购公告 | 实证自购后 40 日平均跑输同类 `-3.21%`，提示营销托底风险 |
| `ALERT_CROWDING` | `RED`（见顶预警） | 基金主风格板块当日触发国信拥挤度极值 | 实证 10 日回调概率 `85.1%`，提示阶段见顶关注止盈 |
| `ALERT_LLM_RISK` | `RED`（基本面异动） | 最新季报检出高风格漂移、经理变更或 LLM 否决 | 提示逻辑破坏，建议结合持仓评估换基 |
| `ALERT_RANK_DECAY` | `YELLOW`（能力衰减） | 基金当日 `Comp3` 排名跌出有效池前 25% | 提示选股动量转弱，进入重点观察 |
| `ALERT_MARKET_WEAK` | `YELLOW`（大盘转弱） | `S7` 温度计处于 `DEFENSIVE` 且 `days_since >= 1`（首推当日不重复亮黄灯，顶部横幅已提示） | 提示全市场进入防御区，提醒对照自身持仓天数权衡 2026 赎回费 |

---

## 3. 数据库 Schema 设计

### 3.1 `DuckDB`（`data/market.duckdb`，时序分析库）

* `fund_nav_daily(fund_code VARCHAR, trade_date DATE, adj_nav DOUBLE, adj_return DOUBLE, PRIMARY KEY(fund_code, trade_date))`
* `index_daily(index_code VARCHAR, trade_date DATE, close DOUBLE, pct_change DOUBLE, volume DOUBLE, amount DOUBLE, turnover_rate DOUBLE, PRIMARY KEY(index_code, trade_date))`
* `comp3_scores_daily(trade_date DATE, fund_code VARCHAR, vol_242 DOUBLE, fit_etf_alpha DOUBLE, peer_rep_resid DOUBLE, inv_dd_area DOUBLE, comp3_score DOUBLE, rank_pct DOUBLE, primary_sector VARCHAR, PRIMARY KEY(trade_date, fund_code))`

### 3.2 `SQLite`（`data/state.sqlite`，WAL 模式，Web 与业务主库）

```sql
CREATE TABLE IF NOT EXISTS fund_meta (
    fund_code TEXT PRIMARY KEY,
    fund_name TEXT NOT NULL,
    fund_type TEXT,
    is_eligible INTEGER DEFAULT 1,
    latest_vol_242 REAL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS market_thermometer (
    trade_date TEXT PRIMARY KEY,
    regime TEXT NOT NULL,              -- OFFENSIVE | BREAKOUT_UNLOCK | DEFENSIVE
    breadth_60 REAL NOT NULL,
    csi300_ret REAL NOT NULL,
    csi300_vol_ratio REAL NOT NULL,
    overheated_sectors_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_recommendations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,
    rank INTEGER NOT NULL,             -- 1=首推, 2-3=并列核心备选
    role TEXT NOT NULL,                -- PRIMARY | BACKUP
    fund_code TEXT NOT NULL,
    fund_name TEXT NOT NULL,
    comp3_score REAL NOT NULL,
    z_fit_etf REAL NOT NULL,
    z_peer_resid REAL NOT NULL,
    z_inv_dda REAL NOT NULL,
    consecutive_days INTEGER DEFAULT 1,
    primary_sector TEXT,
    llm_summary TEXT,
    evolution_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(trade_date, fund_code)
);

CREATE TABLE IF NOT EXISTS tracked_funds (
    fund_code TEXT PRIMARY KEY,
    fund_name TEXT NOT NULL,
    first_rec_date TEXT NOT NULL,
    last_rec_date TEXT NOT NULL,
    rec_count INTEGER DEFAULT 1,
    first_rec_nav REAL,
    latest_nav REAL,
    cum_return_since_rec REAL DEFAULT 0.0,
    excess_vs_csi300 REAL DEFAULT 0.0,
    latest_rank_pct REAL,
    alert_level TEXT DEFAULT 'GREEN',  -- GREEN | YELLOW | RED
    status TEXT DEFAULT 'ACTIVE',      -- ACTIVE | ARCHIVED
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS turning_point_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,
    fund_code TEXT NOT NULL,
    fund_name TEXT NOT NULL,
    alert_code TEXT NOT NULL,          -- ALERT_CAP_LIMIT | ALERT_SELF_BUY | ALERT_CROWDING | ALERT_LLM_RISK | ALERT_RANK_DECAY | ALERT_MARKET_WEAK
    severity TEXT NOT NULL,            -- RED | YELLOW
    title TEXT NOT NULL,
    detail TEXT NOT NULL,
    days_since_first_rec INTEGER,
    fee_tier_hint TEXT,                -- 如 "满180天(0%)" 或 "30-179天(约0.5%)"
    created_at TEXT NOT NULL,
    UNIQUE(trade_date, fund_code, alert_code)
);

CREATE TABLE IF NOT EXISTS veto_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,
    fund_code TEXT NOT NULL,
    fund_name TEXT NOT NULL,
    comp3_score REAL NOT NULL,
    veto_reason TEXT NOT NULL,         -- SKIP_TOP5_PCT | CAP_LIMIT | SELF_BUY | GUOXIN_CROWD | LLM_REPORT_VETO
    detail TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_report_audits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fund_code TEXT NOT NULL,
    report_period TEXT NOT NULL,
    pos_tone_score REAL,
    profitable_investor_ratio REAL,
    stock_turnover_pct REAL,
    style_drift_risk TEXT,
    manager_change_risk INTEGER DEFAULT 0,
    veto_recommended INTEGER DEFAULT 0,
    summary_zh TEXT,
    evidence_quotes_json TEXT,
    audited_at TEXT NOT NULL,
    UNIQUE(fund_code, report_period)
);

CREATE TABLE IF NOT EXISTS evolution_versions (
    version_id TEXT PRIMARY KEY,
    w_fit_etf REAL NOT NULL,
    w_peer_resid REAL NOT NULL,
    w_inv_dda REAL NOT NULL,
    pbo_score REAL,
    spa_pvalue REAL,
    is_active INTEGER DEFAULT 0,
    notes TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ai_review_reports (
    review_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    period_start TEXT,
    period_end TEXT,
    lookback_days INTEGER NOT NULL,
    sample_days INTEGER NOT NULL DEFAULT 0,
    used_llm INTEGER NOT NULL DEFAULT 0,
    model_name TEXT,
    overall_verdict TEXT NOT NULL,
    summary TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    report_json TEXT NOT NULL,
    user_decision TEXT NOT NULL DEFAULT 'PENDING',
    user_note TEXT
);
```

---

## 4. Web 页面交互与 FastAPI 接口规格

### 4.1 四个核心 Web 页面（服务端渲染 Jinja2 + HTMX + ECharts）

| 路由 | 页面名称 | 核心展示模块与交互 |
| :--- | :--- | :--- |
| `GET /` | **今日推荐看板** | 1. 顶部 `S7` 市场温度计横幅（状态徽章、`Breadth_60` 进度条、当日过热板块标签）<br>2. 今日 **Top-3 核心推荐卡片**（1 号首推高亮 + 2 只并列核心，含 `Comp3` 综合分、连续推荐天数、主风格板块、ECharts 三因子雷达图、最新季报 LLM 摘要与原文引用折叠区）<br>3. 右侧/底部“今日红灯反转预警速览”快捷跳转 |
| `GET /tracking` | **跟踪与反转预警中心** | 1. 状态筛选器（全部 / 红灯预警 / 黄灯提示 / 正常跟踪 / 已归档）<br>2. 跟踪列表表格：基金代码/名称、首推日期、**距首推自然日与 2026 赎回费阶梯提示**、自首推累计收益、相对沪深 300 超额、最新 `Comp3` 分位、红/黄/绿信号灯、**一键归档/恢复按钮**（HTMX 局部刷新）<br>3. 点击任意基金展开 ECharts **自首推日起净值走势对比图（基金 vs 沪深 300）** + 历史预警时间轴 |
| `GET /vetos` | **排雷拦截日志** | 1. 日期选择器 + 拦截类型筛选（Top-5% 过热 / 限购 / 自购 / 拥挤度 / 季报风险）<br>2. 当日被拦截的高分基金透明审计表（原始 `Comp3` 得分、拦截规则、具体公告标题或板块依据） |
| `GET /system` | **系统与慢进化管理** | 1. 数据同步健康卡片（最新交易日、有效高权益池数量、DuckDB/SQLite 文件大小与内存状态）<br>2. 当前激活的 Layer 4 `Comp3` 因子权重柱状图与版本历史表<br>3. 历史进化版本 **一键切换/回滚按钮**（POST 接口 + HTMX 刷新） |

### 4.2 FastAPI REST API 清单（`/api/v1/*`）

所有 JSON 接口统一返回 `application/json; charset=utf-8`，遵循 Pydantic v2 响应模型：

| 方法与路径 | 说明 | 核心请求参数 / 响应结构 |
| :--- | :--- | :--- |
| `GET /api/v1/health` | 服务与数据健康检查 | 返回 `status`, `latest_trade_date`, `eligible_fund_count`, `active_tracked_count`, `active_evolution_version` |
| `GET /api/v1/dashboard` | 今日推荐看板聚合数据 | 可选 `?trade_date=YYYY-MM-DD`；返回 `thermometer`, `recommendations` (Top-3), `red_alerts_count`, `veto_count` |
| `GET /api/v1/recommendations/latest` | 获取最新一期 Top-3 推荐 | 返回 `trade_date`, `items: list[RecommendationItem]`（含 `z_fit_etf`, `z_peer_resid`, `z_inv_dda`, `consecutive_days`, `llm_audit`） |
| `GET /api/v1/tracking` | 获取已推基金跟踪列表 | 可选 `?status=ACTIVE\|ARCHIVED&alert_level=RED\|YELLOW\|GREEN`；返回跟踪卡片列表与 `days_since_first_rec`、`fee_tier_hint` |
| `GET /api/v1/tracking/{fund_code}` | 单只跟踪基金详情与净值曲线 | 返回基础信息、`nav_series`（日期、基金累计收益%、沪深 300 累计收益%）与 `alerts` 历史时间轴 |
| `POST /api/v1/tracking/{fund_code}/archive` | 归档/恢复跟踪基金 | Body `{"status": "ARCHIVED" \| "ACTIVE"}`；用于用户标记“已赎回/不再关注” |
| `GET /api/v1/alerts` | 反转与赎回预警明细流水 | 可选 `?trade_date=...&severity=RED\|YELLOW&fund_code=...`；返回按严重程度与日期倒序排列的预警列表 |
| `GET /api/v1/vetos` | 排雷拦截审计日志 | 可选 `?trade_date=...&reason=...`；返回当日或历史被四道硬否决拦截的高分基金 |
| `GET /api/v1/evolution/versions` | 查看所有慢进化权重版本 | 返回全部版本列表及当前 `is_active=1` 权重 |
| `POST /api/v1/evolution/activate/{version_id}` | 激活或回滚至指定权重版本 | 原子切换 `is_active` 标记并写入审计时间戳，返回最新生效配置 |
