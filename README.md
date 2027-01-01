# 基金推荐与预警助手 (`alpha-fund-engine` v2.0)

面向中国 A 股的**纯开放式主动权益基金推荐与反转预警系统**（含轻量浅色金融琥珀风 Web 工作台）。

> **产品定位**：仅提供基金筛选参考、持有天数赎回费提示与反转风险预警，**不含自动交易、仓位比例指令或账户核算**。是否申购、买多少、何时赎回完全由用户自主决定。

---

## 核心功能

- **每日纯净主动权益池清洗**：直连免费数据源，仅保留开放式 `普通股票型 / 偏股混合型 / 灵活配置型` 主份额（剔除债基、ETF、联接、FOF、QDII、定开、持有、`C/E/I` 及后端份额），并通过滚动 `242` 交易日年化波动率 `>= 12%` 清洗低波“伪债基”。
- **`S7` 市场温度计 + 17 行业强弱榜**：仅作环境参考标签，**全年 0 天停推**。
- **`Comp3` 三因子选基引擎**：结合 `ETF 拟合纯 Alpha`、`同类复制残差`、`反向平均回撤面积` 低换手综合打分。
- **实证硬否决与避雷审计**：跳过前 5% 过热冠军（`SKIP_TOP5_PCT`），拦截近 40 日限购（`CAP_LIMIT`）、近 60 日自购（`SELF_BUY`）、行业拥挤极值（`GUOXIN_CROWD`）及可选季报 AI 排雷风险（`LLM_REPORT_VETO`）。
- **已推基金自动跟踪与反转预警**：自动跟踪历史推荐基金，区分红/黄/绿灯并对照《证监会公告〔2025〕22号》（7/30/180 天赎回费阶梯）给出提示；支持归档/恢复。
- **AI 复盘与推荐逻辑体检**（人工闭环）：定期汇总真实运行表现、避雷反事实 20 日检验与因子 Rank IC，给出结构化修改建议（支持接入 DeepSeek 或规则引擎降级），由管理员决定 `采纳待办 / 暂缓 / 忽略`。
- **公网安全控制中心**：`/`、`/tracking`、`/vetos` 公开浏览；`/system` 及全部管理/写接口采用 PBKDF2-SHA256 密码哈希 + 签名 `HttpOnly` Cookie 保护。

---

## 项目目录结构

```text
alpha-fund/
├── README.md                              # 项目说明与快速部署指南
├── AGENTS.md                              # 工程宪章与 AI 编码红线
├── Dockerfile                             # python:3.12-slim + uv 生产镜像
├── docker-compose.yml                     # 单容器部署（web + 内置定时调度线程）
├── pyproject.toml                         # 项目依赖与 uv 配置
├── uv.lock                                # 锁定依赖版本（官方 PyPI 源）
├── .python-version                        # 固定 Python 3.12
├── .env.example                           # 环境变量配置模板
├── .github/workflows/docker-publish.yml   # pytest 门控 + 自动构建推送 GHCR
├── docs/
│   ├── TECH_SPEC.md                       # 技术规格说明书
│   ├── IMPLEMENTATION_PLAN.md             # 分阶段实施路线图与验收状态
│   └── design/
│       └── Stitch - 浅色金融琥珀方案.stitch
├── src/
│   ├── config.py                          # 全局配置与环境变量
│   ├── data/                              # direct_fetcher.py（全量增量采集）、calendar.py（交易日历缓存）
│   ├── db/                                # duckdb_client.py（只读重试）、sqlite_client.py（WAL + busy_timeout）
│   ├── quant/                             # universe.py、comp3.py、thermometer.py、crowding.py、veto_and_alerts.py
│   ├── llm/                               # report_auditor.py（Stage-1 季报严格 Schema 排雷）
│   ├── notify/                            # webhook.py（可选飞书/机器人卡片推送）
│   ├── pipeline/                          # daily_run.py（每日推荐流水线）、scheduler.py（交易日定时调度）
│   ├── evolution/                         # slow_evolve.py、gates.py、ai_reviewer.py（复盘体检）
│   └── web/                               # app.py、api.py、auth.py、jobs.py、labels.py、schemas.py、templates/
└── tests/
    └── test_v2_end_to_end.py              # 量化、鉴权、复盘、Web 页面与 API 端到端测试
```

---

## 本地开发与运行（`uv`）

```powershell
# 1. 安装依赖（含开发测试包）
uv sync

# 2. 初始化并拉取全量真实基金数据 + 生成当日推荐（首次约 2–4 分钟；加 --limit 200 可快速体验）
uv run python -m src.data.direct_fetcher --run-daily --force

# 3. 启动 Web 看板（默认 http://127.0.0.1:8000；RUN_SCHEDULER=1 让控制中心“现在运行”任务有调度线程执行）
$env:RUN_SCHEDULER="1"; uv run uvicorn src.web.app:app --host 127.0.0.1 --port 8000 --workers 1

# 4. 运行测试
uv run pytest -q
```

首次使用请在 `.env` 中设置强密码 `ADMIN_PASSWORD`（示例占位值会被忽略）。网页端“首次设置密码”默认禁用，仅在临时设置 `ALLOW_WEB_SETUP=1` 时可用，设置完成后请移除。登录连续失败会被限速（5 次 / 5 分钟）。

---

## Docker 部署与自动运行（VPS）

推送代码到 GitHub `main` 分支后，GitHub Actions 会自动执行 `pytest -q`，通过后构建 `linux/amd64` 镜像并推送至 `ghcr.io/aries6955/alpha-fund:latest`。

在 VPS 上部署：

```bash
cp .env.example .env
# 编辑 .env：务必设置强密码 ADMIN_PASSWORD，按需填写 DEEPSEEK_API_KEY / WEBHOOK_URL
# 容器以非 root（uid 1000）运行：首次需 mkdir -p data && chown -R 1000:1000 data
# 首次部署可设 RUN_ON_START=1，启动后自动完成首次全量同步

docker compose pull && docker compose up -d
```

- 单容器 `web`：对外提供 Web 工作台（默认端口 `8000`，建议前置 Nginx/Caddy 开启 HTTPS 并设 `COOKIE_SECURE=1`）；容器内同时以后台线程运行每日调度（`RUN_SCHEDULER=1`），按 `Asia/Shanghai` 每交易日盘前 `08:15` 自动执行（拉取上一交易日全量已落地净值与当日早间最新公告，方便在 `15:00` 申赎截止前决策）；若上一交易日净值覆盖率不足 `85%`，每 `15` 分钟重试、最多 `4` 次（在 `09:30` 开盘前收尾），仍未更新则跳过并推送告警。遇到周末/节假日或该交易日已生成结果时自动跳过。每日结果（Top-3 与红灯预警）和任务异常会通过 `WEBHOOK_URL` 推送。
- 网页“控制中心”的手动更新只是向队列提交请求，由同一容器内的调度线程执行（请求处理不做重型计算、不写 DuckDB）。
- 公告接口失败的基金会被标记为“公告未核验”并暂不推荐；失败率 >20% 时整次运行中止，避免限购/自购否决静默失效。

---

## 常用文档

- 工程红线与规范：[AGENTS.md](AGENTS.md)
- 技术规格说明书：[docs/TECH_SPEC.md](docs/TECH_SPEC.md)
- 实施路线图与状态：[docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md)
