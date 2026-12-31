# IMPLEMENTATION_PLAN.md — `alpha-fund-engine` v2.0 实施路线图

本计划面向 Coding Agent（Antigravity）分阶段落地与验证，总计 5 个里程碑（M1–M5）。每个阶段完成后必须通过对应的自动化测试门控，方可进入下一阶段。

## M1：免费直连数据采集与高纯度股票池清洗

* **目标**：彻底替换 `py_mini_racer` 线程不安全接口，落地 `pingzhongdata` 直连净值采集、`JJGG` 公告抓取与 `242d vol >= 12%` 伪债基清洗，并升级 SQLite/DuckDB v2.0 Schema。

* **核心任务**：

  1. 升级 `src/db/sqlite_client.py`：启用 `WAL` 模式，建齐 v2.0 全部 8 张核心表（`fund_meta`、`market_thermometer`、`daily_recommendations`、`tracked_funds`、`turning_point_alerts`、`veto_audit_log`、`llm_report_audits`、`evolution_versions`），自动注入默认 `v2.0.0-equal` 权重版本。

  2. 升级 `src/db/duckdb_client.py`：新增 `comp3_scores_daily` 表，并提供 `get_duckdb_connection(read_only=True)` 给 Web 层无锁查询。

  3. 重构 `src/data/direct_fetcher.py`：实现线程安全 `fetch_pingzhongdata_nav(code)` 与 `fetch_jjgg_events(code)`（提取 `CAP_LIMIT` 与 `SELF_BUY` 公告），附带合规 `User-Agent`、超时与重试。

  4. 新建 `src/quant/universe.py`：实现类别白名单、黑名单与因果滚动 `242d vol >= 12%` 清洗函数。

* **验收门控**：`tests/test_v2_data_universe.py` 全绿；验证 0 Mock 数据依赖，验证伪债基（`<12%` 波动）被准确过滤。

## M2：`Comp3` 选基、`S7` 市场温度计与四道硬否决门

* **目标**：用实证有效的 `Comp3` + 四道硬否决替换旧版已证伪的 Kalman Pure Alpha 链路，并将 `S7` 转为无失声市场温度计。

* **核心任务**：

  1. 新建 `src/quant/comp3.py`：实现 `Peer_Rep_Resid`（Top-5 同类复制残差）、`fitETF_Alpha_Lasso`（非负 LASSO `<=4` ETF 拟合纯 Alpha）与 `Inv_DD_Area`（反向平均回撤面积），支持按当前激活版本权重加权合成。

  2. 新建 `src/quant/thermometer.py`：实现 `S7` 日度状态机（`Breadth_60` `[0.30, 0.40]` 滞后双阈值 + 沪深 300 放量突破解锁），输出 `OFFENSIVE` / `BREAKOUT_UNLOCK` / `DEFENSIVE` 环境标签及当日过热行业清单。

  3. 新建 `src/quant/veto_and_alerts.py`：实现四道实证硬否决门（`SKIP_TOP5_PCT`、`CAP_LIMIT`、`SELF_BUY`、`GUOXIN_CROWD`），生成 **Top-3 核心推荐（1 首推 + 2 并列核心）**，并将所有拦截记录写入 `veto_audit_log`。

* **验收门控**：`tests/test_v2_quant_veto.py` 全绿；验证无论 `S7` 为 `OFFENSIVE` 还是 `DEFENSIVE` 均正常产出 Top-3 推荐（0 天失声），验证前 5% 过热基金与限购/自购基金被准确拦截并落库。

## M3：已推基金跟踪、反转预警引擎与 LLM 季报审计

* **目标**：建立“已推基金自动入池 → 每日 5 类反转信号扫描 → 2026 赎回费天数提示”的完整跟踪闭环，并接入 Stage-1 严格 Schema LLM 季报排雷。

* **核心任务**：

  1. 完善 `src/quant/veto_and_alerts.py` 中的 `update_tracking_and_alerts()`：

     * 将当日 Top-3 自动写入/更新至 `tracked_funds`（计算连续推荐天数、距首推自然日、自首推累计收益与相对沪深 300 超额）。

     * 对所有 `ACTIVE` 跟踪基金扫描 5 类反转信号（`ALERT_CAP_LIMIT`、`ALERT_SELF_BUY`、`ALERT_CROWDING`、`ALERT_LLM_RISK`、`ALERT_RANK_DECAY`、`ALERT_MARKET_WEAK`），按严重级别（`RED` / `YELLOW` / `GREEN`）更新信号灯并写入 `turning_point_alerts`。

     * 计算 `fee_tier_hint`（`<7天 1.5%` / `7-29天 1.0%` / `30-179天 约0.5%` / `>=180天 0%`）供用户自主权衡。

  2. 升级 `src/llm/report_auditor.py`：严格限制 LLM 为 Stage-1 JSON Schema 结构化抽取，强制校验 `evidence_quotes` 非空，抽取结果落入 `llm_report_audits`。

  3. 新建 `src/pipeline/daily_run.py`：串联 M1–M3 全流程，支持命令行 `python -m src.pipeline.daily_run` 一键运行并输出日报摘要。

* **验收门控**：`tests/test_v2_tracking_alerts.py` 全绿；验证红/黄/绿灯分级逻辑、归档后停止预警、LLM 空引用拒绝生效。

## M4：轻量 FastAPI + Jinja2/HTMX + ECharts Web 看板

* **目标**：交付可在 1C2G VPS 长期稳定运行（RSS `< 150MB`）的 4 页面 Web 看板与完整 `/api/v1/*` REST API。

* **核心任务**：

  1. 新建 `src/web/app.py`、`src/web/api.py`、`src/web/pages.py` 与 `src/web/schemas.py`。

  2. 新建 4 套响应式中文页面模板（`src/web/templates/`）：

     * `base.html`：深色/浅色清爽金融看板导航栏与状态脚标。

     * `dashboard.html`（`/`）：`S7` 市场温度计 + 今日 Top-3 核心推荐卡片 + ECharts 三因子雷达图 + LLM 季报引用折叠面板 + 红灯预警速览。

     * `tracking.html`（`/tracking`）：跟踪观察池筛选表 + 2026 赎回费阶梯提示 + HTMX 一键归档/恢复 + ECharts 自首推日净值对比折线图与预警时间轴。

     * `vetos.html`（`/vetos`）：排雷拦截日志按日期与类型筛选表。

     * `system.html`（`/system`）：数据健康卡片 + Layer 4 权重柱状图 + 进化版本一键激活/回滚。

  3. 仅使用 `read_only=True` 短连接读取 `DuckDB` 净值曲线，防止阻塞盘后同步。

* **验收门控**：`tests/test_v2_web_api.py` 使用 `fastapi.testclient.TestClient` 验证全部 4 个 HTML 页面返回 `200 OK`、全部 10 个 `/api/v1/*` 接口返回合规 JSON、归档与版本回滚状态持久化生效。

## M5：Layer 4 离线慢进化与 VPS 部署脚本

* **目标**：落地离线季度因果滚动 ICIR `[0.20, 0.50]` 权重进化脚本与 1C2G VPS 生产部署配置。

* **核心任务**：

  1. 升级 `src/evolution/slow_evolve.py`：在本地 PC / CI 上基于严格扩展窗口计算 `Comp3` 三因子 120 交易日因果 Rank ICIR，输出裁剪在 `[0.20, 0.50]` 的新权重候选并附带 `CSCV PBO` 与 `Hansen SPA` 审计报告，生成待人工审批的 `evolution_versions` 记录（默认 `is_active=0`）。

  2. 更新 `pyproject.toml` 与部署说明（`uvicorn src.web.app:app --host 0.0.0.0 --port 8000 --workers 1` + 每日 `19:30` 盘后 Cron）。

* **验收门控**：`pytest -q` 全量通过；使用真实缓存数据运行一次 `daily_run` 填充本地数据库，启动 Web 路由端到端冒烟验证通过，并重新打包 `alpha-fund-engine.zip`。

---

## 当前落地状态（2026-12-31）

- **M1–M4 已落地并验证通过**：直连全量增量采集（`src/data/direct_fetcher.py` + `calendar.py`）、`Comp3` + `S7` 温度计 + 硬否决与跟踪预警、Stage-1 LLM Schema 校验、浅色金融琥珀侧边栏工作台（Stitch Plan B）与管理员密码鉴权。
- **扩展能力已落地**：`src/pipeline/scheduler.py`（交易日定时调度）、`src/evolution/ai_reviewer.py`（人工闭环复盘体检）、`Dockerfile` + `docker-compose.yml` + GitHub Actions 自动构建 GHCR 镜像。
- **后续可选演进**：配置 `DEEPSEEK_API_KEY` 启用季报 PDF 抽取与 AI 复盘推理；运行满 1 个季度后触发 Layer 4 离线慢进化并经 PBO/SPA 门控审批。