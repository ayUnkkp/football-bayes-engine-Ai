AI make
# DFIS Football Narrative Engine（DFIS 足球战况推演与叙事引擎）

基于 **FastAPI + ESPN 赛事数据 + Gemini 联网情报与战术解说 + 泊松/Dixon-Coles 胜负与比分分布模型 + Supabase 持久化** 的足球比赛实时分析与叙事系统。

支持从**赛前伤停与发布会情报校准**、**官方首发与跨场轮换对比**，到**滚球实时动态更新**、**中场深度综述**，以及**赛后复盘与历史准确率对比**的全周期自动化驱动与手动强制刷新。

---

## 核心特性

* **全阶段叙事与战况推演**
  * **赛前情报校准（`PREMATCH_INTEL`）**：结合伤停动态、赛程背景与联网检索情报解读备战态势，并支持通过 `===MOD===` 输出量化的主客队及总进球战力修正系数。
  * **首发与轮换分析（`LINEUP`）**：对比本场首发/替补名单与上一场首发阵容，统计留用人数、轮换人数及进出球员，评估阵容磨合与体能影响。
  * **滚球实时解读（`LIVE_TICK`）**：跟踪进球、红黄牌、换人/伤退、控球、射门/射正、角球、扑救等箱型数据，动态更新剩余时间胜平负概率与比分分布矩阵。
  * **中场综述与下半场前瞻（`HALFTIME`）**：总结上半场节奏与技术统计，结合替补席后手评估下半场走势。
  * **赛后深度复盘（`FULLTIME`）**：回顾全场转折点、关键球员表现与赛果合理性。
* **可调权重四因子底盘估算**
  * 融合**积分榜排名/积分差**、`matches_history` **近期完赛战绩走势**、**主客场属性**以及**伤停/交锋因素**计算基础进球期望，并做权重归一化与上下限裁剪（`clamp`），避免单一字段异常导致初盘失真。
* **容错与降级机制**
  * Gemini 联网检索（`google_search`）请求超时或异常时，支持自动降级为直连推理重试，并在无法获取模型输出时回退到结构化兜底文案，同时记录 `ai_status` 便于排查。
* **定时巡检与单场强制刷新**
  * 提供 `/tick` 定时巡检接口与 `/force-match/{match_id}` 单场强制刷新接口（支持指定 `mode`）。

---

## 项目结构

```text
.
├── app.py          # FastAPI 后端服务、概率矩阵计算、AI 叙事生成与巡检调度
├── index.html      # 前端展示页面（赛况时间轴、胜算走势与比分分布等）
└── README.md       # 项目说明文档

```

> 注：实际运行依赖 Supabase 中的 `matches_history` 与 `prediction_snapshots` 数据表（具体字段见下方说明）。

---

## 环境变量配置

运行后端前需配置以下环境变量：

| 变量名 | 必填 | 说明 |
| --- | --- | --- |
| `SUPABASE_URL` | 是 | Supabase 项目 URL（例如 `https://xxxx.supabase.co`） |
| `SUPABASE_SERVICE_KEY` | 推荐 | Supabase Service Role Key（若未设置，会回退读取 `SUPABASE_KEY`） |
| `SUPABASE_KEY` | 否 | Supabase API Key（当未设置 `SUPABASE_SERVICE_KEY` 时使用） |
| `GEMINI_API_KEY` | 推荐 | Google Gemini API Key，用于生成战术解读、情报分析与战力微调；为空时使用兜底逻辑 |

### 本地示例（`.env` 或 shell）

```bash
export SUPABASE_URL="[https://your-project.supabase.co](https://your-project.supabase.co)"
export SUPABASE_SERVICE_KEY="your-service-role-key"
export GEMINI_API_KEY="your-gemini-api-key"

```

---

## 本地启动与调试

### 1. 安装依赖

```bash
pip install fastapi uvicorn httpx

```

### 2. 启动服务

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000

```

服务启动后可访问：

* 健康检查：`http://127.0.0.1:8000/health`
* 交互式接口文档：`http://127.0.0.1:8000/docs`

---

## API 接口说明

### 1. 健康检查

* `GET /` 或 `GET /health`
* 返回服务状态、`ai_enabled` 标识与当前 UTC 时间。

### 2. 批量巡检更新

* `GET /tick` 或 `POST /tick`
* 扫描预设主流联赛在时间窗口内的赛事，按比赛状态与触发条件写入 `prediction_snapshots` 并更新 `matches_history`。

### 3. 单场强制刷新

* `GET /force-match/{match_id}` 或 `POST /force-match/{match_id}`
* 可选查询参数 `mode`：`AUTO`、`PREMATCH_INTEL`、`LINEUP`、`HALFTIME`、`FULLTIME`、`LIVE_TICK`。

示例：

```bash
curl -X POST "[http://127.0.0.1:8000/force-match/espn_123456?mode=PREMATCH_INTEL](http://127.0.0.1:8000/force-match/espn_123456?mode=PREMATCH_INTEL)"

```

---

## 数据库表结构约定（Supabase）

后端通过 Supabase REST API 操作以下两张核心表：

1. **`matches_history`**
* 存储比赛基础信息（`match_id`、`league`、`home_team`、`away_team`、`match_date`、`status`、`home_score`、`away_score`）、战力修正系数（`ai_home_mod`、`ai_away_mod`、`total_goals_mod`）以及总结文本（`ai_summary`）。


2. **`prediction_snapshots`**
* 存储各时间节点/触发事件下的胜平负概率（`prob_home`、`prob_draw`、`prob_away`）、分钟数（`minute`）、阶段标签（`stage_label`）以及包含比分矩阵与 `_dfis_meta` 元数据的 `top_scores`。



---

## 常见问题排查

1. **赛前解读出现较简短的模板内容**
* 检查 `GEMINI_API_KEY` 是否已正确注入环境变量；查看返回结果或快照元数据中的 `ai_status`，确认是否为联网检索超时、限流或接口报错触发了兜底逻辑。


2. **初盘主客队胜率与预期存在偏差**
* 检查底盘四因子权重（综合强弱、近期状态与赛程、主客场属性、交锋与伤停）及积分榜/历史完赛记录是否充足，并在赛前情报或首发公布阶段结合 `===MOD===` 进行校准。


3. **强制刷新未拉取到最新比赛详情**
* 确认 `match_id` 是否存在于 `matches_history` 或对应 ESPN 赛事 ID 是否在查询的联赛范围内。



```

<ElicitationsGroup message="这份 README 已按当前代码能力整理好。接下来你可以按需继续完善文档或工程细节：">
  <Elicitation label="补充 Supabase 建表 SQL 语句到 README 中" query="请帮我写出 matches_history 和 prediction_snapshots 在 Supabase 中的建表 SQL 语句，方便初始化数据库。"/>
  <Elicitation label="写一份部署到 Render 或 Railway 的配置说明" query="请帮我补充一份将 FastAPI 后端和前端部署上线并配置定时调用 /tick 的说明。"/>
</ElicitationsGroup>

```
