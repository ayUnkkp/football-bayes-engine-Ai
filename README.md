# DFIS 足球动态预测与比赛分析系统

> Dynamic Football Intelligence System
>
> 本文档以当前 main 分支代码为准，只公开已经存在于代码、数据库迁移和前端中的算法与功能。未实现、未验证或依赖外部部署的能力会明确标注，不把规划写成现成功能。
> 
> https://ayunkkp.github.io/football-bayes-engine-Ai/
> 
> **当前稳定版本：`4.01`**（2026-12-15，杯赛轮次展示与赛事元数据同步）。该版本号标识当前稳定发布基线，不代表预测准确率已通过充分样本外验证。

## 目录

1. 系统定位
2. 已实现功能清单
3. 架构与数据流
4. 数据来源
5. 赛前进球期望 λ
6. 负二项比分分布
7. Dixon–Coles 修正
8. 五态环境混合模型
9. 滚球动态危险率
10. 阵容、轮换与球员代理评分
11. 比赛状态、控场、开放度和不确定性
12. 代理 xG、大小球和 BTTS
13. Gemini AI 分析
14. 赛后球队评级学习
15. 比赛档案与球队长期特征
16. 前端功能
17. /tick 自动巡检和自动学习条件
18. 数据库结构与迁移
19. 环境变量和部署
20. API 文档
21. 回测与验证
22. 限制、未实现项目与排错

---

# 1. 系统定位

DFIS 由三个协作部分组成：

| 子系统 | 职责 | 技术 |
|---|---|---|
| 概率引擎 | λ、比分矩阵、胜平负、大小球、BTTS、滚球概率 | Python 数学函数 |
| AI 分析引擎 | 赛前情报、阵容解读、比赛叙事和赛后复盘 | Gemini API |
| 数据与学习引擎 | 保存比赛、快照、档案、球队评级 | Supabase / PostgreSQL |

**AI 负责解释、情报补充和有限的赛前修正；本地 Python 模型负责概率计算。** AI 的文字结论不是概率计算本身。赛前 AI 可输出限定范围内的量化修正系数，后端再重新计算 λ 和概率；滚球概率主要由本地动态模型计算。

DFIS 的目标是让每次预测都能追溯到输入数据、公式和参数，而不是把一个数字包装成黑箱结论。

## 1.1 预测阶段

- 赛前初始分析。
- 赛前 6 小时情报更新。
- 赛前伤停和备战情报分析。
- 官方首发、替补与轮换分析。
- 比赛中关键事件更新。
- 中场复盘。
- 比赛结束后的复盘。
- 历史快照、球队评级学习和比赛特征归档。

## 1.2 必须区分的概念

- λ 是预期进球，不是实际比分，也不是胜率。
- 代理 xG 是 DFIS 根据射门统计估算的指标，不是 ESPN 官方 xG。
- 球队评级是攻防乘数，不是球员能力数据库。
- 学习成功表示参数写入成功，不代表准确率已经提高。
- /tick 是巡检 API，不是自动运行的定时器。必须由外部调度器定期请求。

---

# 2. 已实现功能清单

| 功能 | 当前状态 | 说明 |
|---|---|---|
| ESPN 赛事读取 | 已实现 | 后端请求代码配置的赛事 scoreboard 和比赛详情 |
| 赛前 λ | 已实现 | 联赛主客场基准、双方近期状态、动态球队评级、保守对手修正及独立残差 ML |
| 负二项比分分布 | 已实现 | 允许方差大于均值 |
| Dixon–Coles | 暂停用于正式波胆 | 固定 rho=-0.10 已关闭，避免未经校准地抬高 0-0/1-1 |
| 五态环境混合 | 部分启用 | 赛前波胆先使用单一基准分布；滚球仍保留五态混合 |
| 8×8 波胆矩阵 | 已实现 | 0–7 球矩阵，8+ 单独统计 |
| DFIS 现实判断比分 | 已实现 | 结合最可能 1X2 方向与 λ 进球中枢选择场景比分，不改动数学矩阵概率 |
| 1X2 概率 | 已实现 | 从比分联合分布求和 |
| 大小球 / BTTS | 已实现 | 从比分联合分布求和 |
| 滚球危险率递推 | 已实现 | 0.5 分钟步长 |
| 滚球贝叶斯实时进攻后验 | 已实现（v2，待样本外验证） | Gamma-Poisson 机会创造 + Beta-Binomial 非点球射正转化；缺失射门数据不当作零机会 |
| 红牌状态影响 | 已实现 | 少打一方/多打一方的危险率特征 |
| 首发和轮换 | 已实现 | 使用首发、替补及历史快照 |
| AI 文字分析 | 已实现 | 依赖 Gemini Key 和外部服务可用性 |
| 赛后评级学习 | 已实现 | 实际进球误差 + 小权重射正过程信号 |
| 比赛档案 | 已实现 | match_feature_archive |
| 球队长期统计视图 | 已实现 | team_feature_profiles |
| 历史数据分页读取 | 已实现 | 后端分页函数 |
| 前端概率走势和时间轴 | 已实现 | 使用保存的 prediction_snapshots |
| 外部定时任务 | 仓库未包含 | 需要 Render Cron Job 或外部 cron |
| 逐场学习账本 | 已实现 | match_learning_ledger 与数据库原子事务共同防止重复学习和并发覆盖 |
| 自动超参数寻优 | 未实现 | 参数目前为代码中的固定启发式值 |
| 样本外准确率提升证明 | 未完成 | 需要严格回测 |

---

# 3. 架构与数据流

~~~text
ESPN 赛事数据
      |
      v
FastAPI / app.py
      |
      +---- 比赛状态、比分、时钟
      +---- 技术统计、首发、替补
      +---- 进球、红黄牌、换人等事件
      |
      v
本地特征构建
      |
      +--------------------+
      |                    |
      v                    v
本地概率引擎            Gemini AI
λ / 比分矩阵            文字分析
1X2 / O-U / BTTS        赛前量化修正
滚球危险率              换人辅助分析
      |                    |
      +---------+----------+
                |
                v
       Supabase 持久化
       matches_history
       prediction_snapshots
       team_ratings
       match_feature_archive
       team_feature_profiles
                |
                v
         下一场读取球队状态
~~~

单场更新的大致顺序：

1. 读取 ESPN 比赛状态和可用数据。
2. 读取 Supabase 比赛、快照、评级和球队特征汇总。
3. 计算近期状态和赛事基准。
4. 估计基础 λ。
5. 使用球队评级、长期 GF/GA 和射正率修正 λ。
6. 根据阵容、比分、开放度和不确定性构造比赛状态。
7. 赛前计算比分联合分布；滚球先计算剩余危险率，再计算最终比分分布。
8. 调用 Gemini 生成阶段性文字分析。
9. 保存快照、概率、事件、统计和模型元数据。
10. 完赛时尝试归档比赛并更新球队评级。

---

# 4. 数据来源

## 4.1 ESPN 赛事数据

代码配置的主要赛事包括：

- 英超、西甲、意甲、德甲、法甲
- 欧冠、欧联

额外赛事搜索配置包括：

- 欧协联
- 英格兰足总杯、英格兰联赛杯
- 西班牙国王杯
- 意大利杯
- 德国杯
- 法国杯

赛事配置不代表每场比赛都有完整数据。不同赛事的阵容、技术统计和事件覆盖率可能不同。

## 4.2 技术统计字段

后端会提取可用的：

- 控球率
- 射门、射正
- 角球
- 扑救
- 犯规
- 黄牌、红牌
- 越位
- 首发、替补名单

字段缺失时，不应把缺失误解成观测值 0。特征派生函数会保留 None 等缺失状态。

## 4.3 数据可信度

代码定义的可信度类别：

| 标签 | 含义 |
|---|---|
| observed | 数据源直接观测 |
| estimated | 根据现有数据估算 |
| missing | 没有可用数据 |
| low_confidence | 有数据但可信度较低 |

射门、射正等来自数据源时属于观测数据；代理 xG 属于估算数据。

## 4.4 外部数据源与服务（按当前代码核对）

| 来源 | 实际使用内容 | 在 DFIS 中的用途 | 重要边界 |
|---|---|---|---|
| [ESPN Soccer public endpoints](https://site.api.espn.com/apis/site/v2/sports/soccer) | 赛程、赛果、比赛状态、比分、技术统计、事件、球队/球员资料、阵容、伤停报告和新闻 | 主要比赛数据入口；构建赛前与滚球特征；补充伤停和新闻上下文 | 使用 ESPN 网站所用的公开接口路径，**不是 ESPN 官方承诺稳定的开发者 API**。接口字段、可用性和赛事覆盖可能变化；不能保证每场都有完整阵容、统计或伤停 |
| [Google News RSS](https://news.google.com/rss) | 按球队名称和关键词检索的近期新闻标题、发布时间和摘要 | 为赛前 Gemini 分析提供伤停、训练、发布会、阵容等新闻线索 | RSS 搜索结果不是权威伤停数据库；新闻可能重复、过期、误匹配或缺少全文。模型应把它当作待核实情报，而非确定事实 |
| [Google Gemini API](https://ai.google.dev/gemini-api/docs) | Gemini 文本生成；请求中启用 Google Search 工具时的检索增强结果 | 生成赛前/赛中说明、情报归纳；在代码允许的范围内提供有限的赛前量化修正 | AI 文本不是概率引擎。最终 λ、比分矩阵和概率由本地 Python 模型计算；API 不可用或未配置 Key 时会走降级路径。检索结果也不保证完整或正确 |
| [Supabase](https://supabase.com/docs) / PostgreSQL | DFIS 自己保存的比赛历史、预测快照、球队评级、学习账本、比赛档案和球队特征汇总 | 持久化、历史特征读取、赛后学习、回测数据和跨请求状态 | Supabase 是本项目的数据存储层，不是外部足球事实数据供应商。数据库里已有的历史记录不等于实时、完整的全球赛事数据库 |
| [Render](https://render.com/docs) | 应用部署、运行日志、服务和外部 Cron 调度 | 托管 FastAPI 服务；外部调度器定期调用 `/tick` | Render 不提供足球比赛数据。仓库中的 `/tick` 是巡检入口，本身不是自动运行的定时器 |
| [GitHub 仓库](https://github.com/ayUnkkp/football-bayes-engine-Ai) | 本项目源代码、测试和数据库迁移文件 | 算法实现、版本管理和部署来源 | GitHub 不是比赛数据源 |

### ESPN 接口使用范围

代码中配置的主要赛事为英超、西甲、意甲、德甲、法甲、欧冠和欧联；额外搜索/调度配置包括欧协联、英格兰足总杯、英联杯、西班牙国王杯、意大利杯、德国杯和法国杯。**配置了赛事 slug 不代表 ESPN 一定提供该赛事的全部数据。**

当前代码可访问的 ESPN 数据类型包括：

- 比赛 scoreboard / summary：赛程、比分、状态、比赛事件和可用技术统计。
- 球队与球员资料：球队身份、球员身份、名单和可用球员统计。
- 阵容：首发与替补；是否已确认取决于比赛数据源的实际发布状态。
- 伤停：比赛摘要中可用的伤停记录，以及联赛级 injury feed。
- 新闻：ESPN 联赛新闻接口；赛前补充检索使用 Google News RSS。

ESPN 公开接口的实现位置主要在 `app.py`。球员统计还会访问 ESPN Core / Common API 路径。由于这些接口没有面向本项目的正式 SLA，DFIS 对请求失败、字段缺失和缓存过期进行降级处理，但不能保证第三方接口持续可用。

### 数据来源优先级与缺失值原则

1. **比赛事实和统计**：优先使用 ESPN 返回的结构化比赛数据。
2. **伤停与新闻**：使用 ESPN 伤停/新闻记录，并以 Google News RSS 补充线索；新闻不自动等同于已确认伤停。
3. **球队长期状态**：使用 Supabase 中由历史比赛和赛后学习逐步积累的 DFIS 记录。
4. **算法估算值**：代理 xG、球员代理评分、比赛开放度和部分战术/体能特征由 DFIS 根据现有输入计算，必须标记为估算或代理指标。
5. **缺失字段**：没有数据时保留 missing / None，不得把缺失当成 0，也不得虚构阵容、伤病、xG 或比赛事件。

## 4.5 算法与学术参考

以下资料用于说明 DFIS 所采用的统计方法背景。**它们是方法学参考，不是 DFIS 的外部数据源，也不表示代码逐字复现了论文中的完整模型。** 当前实现包含大量项目自定义的特征、收缩、边界、混合和更新规则。

| 主题 | 参考资料 | 在 DFIS 中的关系 |
|---|---|---|
| 足球比分与攻防强度的 Poisson 建模 | M. J. Maher (1982), *Modelling association football scores*, *Statistica Neerlandica*, 36(3), 109–118. [DOI](https://doi.org/10.1111/j.1467-9574.1982.tb00782.x) | 足球进球计数、球队进攻/防守强度建模的经典研究背景；DFIS 当前 λ 与比分分布是项目自己的实现 |
| 动态球队表现与低比分修正 | M. J. Dixon & S. G. Coles (1997), *Modelling Association Football Scores and Inefficiencies in the Football Betting Market*, *JRSS Series C*, 46(2), 265–280. [DOI](https://doi.org/10.1111/1467-9876.00065) | Dixon–Coles 低比分修正的参考来源。DFIS 保留相关函数作实验参考，但当前正式预测已关闭固定 rho 修正 |
| Elo 评级思想 | Arpad E. Elo (1978), *The Rating of Chessplayers, Past and Present*, Arco Publishing | 动态相对评级思想的背景参考。DFIS 将评级思想用于球队，并加入联赛层级、样本量、时间新鲜度和跨联赛证据等足球场景规则 |
| Ridge 正则化 | A. E. Hoerl & R. W. Kennard (1970), *Ridge Regression: Biased Estimation for Nonorthogonal Problems*, *Technometrics*, 12(1), 55–67. [DOI](https://doi.org/10.1080/00401706.1970.10488634) | 独立残差 ML 层使用 Ridge 正则化；训练/启用门槛和 λ 限幅属于 DFIS 自定义策略 |
| Gamma–Poisson、Beta–Binomial | 标准共轭先验与后验更新关系 | 用于滚球机会创造和射正转化的后验更新；具体权重、先验强度和证据折扣由 DFIS 实现 |

## 4.6 当前没有接入、不得误认为已接入的来源

- **没有官方 xG 数据供应商**：当前 xG 是基于射门等可用统计构造的代理 xG，不是 Opta、StatsBomb、Wyscout 或 ESPN 官方 xG。
- **没有赔率 API**：当前不能声称已从博彩公司或赔率聚合商实时读取赔率，也不能声称已完成赔率市场校准。
- **没有独立、完整的全球伤病数据库**：伤停取决于 ESPN feed 和新闻检索的实际覆盖。
- **没有完整球员能力数据库**：球员评分是基于位置、出场频率和现有比赛资料的代理评分，不等于真实球员能力评分。
- **没有保证覆盖所有联赛和所有赛季的历史数据库**：球队评级和跨级别比较的可靠程度受 Supabase 实际存量、球队身份匹配和历史赛事覆盖影响。
- **没有自动获取所有赛事官方积分榜/晋级情景的通用数据源**：缺少可靠输入时，比赛重要性保持中性，不凭空推断。

## 4.7 开源项目与工程思路参考

本节列出与 DFIS 设计方向相关、值得对照的公开项目。它们用于**研究和比较建模/工程思路**，不代表 DFIS 复制了其代码、采用了其数据源，或与作者存在合作关系。除非某一具体实现已能在 DFIS 源码、提交记录或依赖清单中核实，否则不将其描述为直接代码来源。

| 项目 | 可参考的公开思路 | DFIS 的关系与边界 |
|---|---|---|
| [callumfm/dixon-coles](https://github.com/callumfm/dixon-coles) | 足球比分 Poisson / Dixon–Coles、球队攻防参数和历史比赛时间衰减 | 用于对照传统赛前比分模型的结构；DFIS 自己实现 λ、比分分布和跨级别先验，当前正式预测不启用固定 rho 修正 |
| [Hicruben/theopenmodel](https://github.com/Hicruben/theopenmodel) | Elo 评级、Dixon–Coles 比分分布、Monte Carlo 模拟及可复现预测流程 | 用于比较透明、可解释的预测流水线；DFIS 不等同于该项目，也不直接采用其数据接口或整套模型 |
| [footBayes](https://github.com/LeoEgidi/footBayes/) | Bayesian 足球比分模型、动态球队能力、不同比分分布的估计方法 | 用于拓展 Bayesian 足球建模的理论参照；DFIS 的 Gamma–Poisson / Beta–Binomial 滚球证据更新为项目自有实现 |
| [AbdoDameen/football-analytics](https://github.com/AbdoDameen/football-analytics) | 开放数据导入、特征工程、模型比较、数据质量检查和分析流水线 | 用于参考足球分析项目的工程组织方式；该项目使用的 StatsBomb open data 不是 DFIS 当前比赛数据源 |
| [yukunai/football-predictor](https://github.com/yukunai/football-predictor) | 球队级预测、Elo prior、Dixon–Coles 与概率校准的模块边界 | 作为同类系统架构的比较对象；不属于 DFIS 的运行依赖或已确认的直接代码来源 |

### DFIS 自主设计与改造边界

DFIS 并非单一论文或某个 GitHub 项目的复刻。当前系统把不同领域的方法组合成自己的流水线，并针对实际数据质量和生产运行约束增加了项目级机制：

- **赛前强弱判断**：Poisson λ 与全局球队 Elo、联赛级别先验、跨联赛历史桥接证据组合；对小样本球队评级进行收缩，并按证据可靠度控制冲突。
- **动态球队状态**：长期实力与近期状态分开处理，避免一两场比赛或低样本表现直接改写球队真实实力。
- **滚球更新**：把比赛新增事件与累计状态做对账，再以 Bayesian evidence 更新进攻创造和射正转化；不把缺失统计当成零。
- **赛后学习**：基础球队评级更新、历史比赛特征归档和受时间切分约束的残差学习保持不同职责，避免同一场比赛重复学习或信息泄漏。
- **生产约束**：缓存、更新节奏、数据缺失降级、版本记录和回测门槛属于 DFIS 自己的工程设计。

上面这些是对当前架构的概括，不意味着所有实验模块都已开启，也不意味着已通过充分的样本外验证。具体启用状态以代码版本、模型诊断和测试结果为准。

## 4.8 代码来源索引

| 文件 | 负责内容 |
|---|---|
| [app.py](app.py) | ESPN 数据请求、Google News RSS、Gemini 调用、赛前/滚球流程、API 路由和数据持久化编排 |
| [global_elo.py](global_elo.py) | 全局球队评级、联赛层级先验、跨联赛强度修正 |
| [form_adjustment.py](form_adjustment.py) | 近期状态与基础 λ |
| [bayesian_evidence.py](bayesian_evidence.py) | 滚球累计证据对账与贝叶斯状态更新 |
| [ml_engine.py](ml_engine.py) | 残差模型与概率校准训练/应用 |
| [match_context.py](match_context.py) | 赛程间隔、疲劳与赛前情景特征 |
| [tactical_matchup.py](tactical_matchup.py) | 对手风格/过程证据上下文与学习记录 |
| [player_performance.py](player_performance.py) | 球员表现代理特征和历史球员档案 |
| [matchup_backtest.py](matchup_backtest.py)、[probability_backtest.py](probability_backtest.py) | 对手修正和概率档案的回测评估 |

---

# 5. 赛前进球期望 λ

核心函数：estimate_base_lambdas()

- λH：主队预期进球。
- λA：客队预期进球。
- λTotal = λH + λA。

当前模型组合联赛基准、近期 GF/GA、球队动态评级、档案长期 GF/GA 和历史射正率。

## 5.1 联赛基准

代码为英超、西甲、意甲、德甲、法甲、欧冠、欧联及部分杯赛配置 avg_h、avg_a、赛事类型和离散程度。未知赛事使用 DEFAULT_COMP_PROFILE。

这些数值是代码内配置的基准，并非每次请求都从全联赛实时重新拟合的均值。

## 5.2 近期进攻和防守状态

当双方均有近期状态时，读取：

- h_gf：主队近期平均进球
- h_ga：主队近期平均失球
- a_gf：客队近期平均进球
- a_ga：客队近期平均失球

相对强度：

~~~text
h_atk_rel = clamp(h_gf / avg_h, 0.65, 1.50)
a_def_rel = clamp(a_ga / avg_a, 0.65, 1.50)
a_atk_rel = clamp(a_gf / avg_a, 0.65, 1.50)
h_def_rel = clamp(h_ga / avg_h, 0.65, 1.50)
~~~

状态期望：

~~~text
form_lambda_h = avg_h × sqrt(h_atk_rel × a_def_rel)
form_lambda_a = avg_a × sqrt(a_atk_rel × h_def_rel)
~~~

与联赛基准混合：

~~~text
普通联赛 w_form = 0.55
杯赛     w_form = 0.45

lambda_h = (1 - w_form) × avg_h + w_form × form_lambda_h
lambda_a = (1 - w_form) × avg_a + w_form × form_lambda_a
~~~

杯赛会先把近期 GF/GA 向赛事基准均值收缩，减少跨赛事环境差异造成的极端值影响。

## 5.3 动态球队评级与对手修正（当前 app.py）

team_ratings 保存：

- attack_strength：进攻乘数，1.0 为中性。
- defense_weakness：防守失球倾向乘数，1.0 为中性；越高表示更容易让对手进球。
- matches_learned：累计学习场次。
- updated_at：更新时间。

每支球队的评级可靠度独立收缩：

~~~text
R_i = n_i / (n_i + 5)

attack_effective_i = 1 + R_i × (attack_raw_i - 1)
defense_effective_i = 1 + R_i × (defense_raw_i - 1)
~~~

原始攻防系数限制在 0.60–1.75。新球队 n=0 时有效系数为 1.0，不会因缺少样本被当作强队或弱队。

对手 matchup 因子：

~~~text
M_home = home_attack_effective × away_defense_weakness_effective
M_away = away_attack_effective × home_defense_weakness_effective
~~~

当前版本保留原有近期状态 λ 作为基准，不再用一套独立 λ 替换它：

~~~text
baseline_lambda_home = existing_form_lambda_home
baseline_lambda_away = existing_form_lambda_away

max_matchup_weight = 0.35（普通联赛）
max_matchup_weight = 0.30（杯赛）

w = max_matchup_weight × max(R_home, R_away)

adjustment_home = clamp(1 + w × (M_home - 1), 0.78, 1.22)
adjustment_away = clamp(1 + w × (M_away - 1), 0.78, 1.22)

matchup_lambda_home = baseline_lambda_home × adjustment_home
matchup_lambda_away = baseline_lambda_away × adjustment_away
~~~

这里使用 max(R_home, R_away)，允许已有评级的一方先提供有限信息；另一方的未知评级仍收缩到中性 1.0。对手修正幅度另受 0.78–1.22 限制。

## 5.4 近期状态基准

近期状态取每队最近最多 5 场，已按比赛日期半衰期、赛事、主客场、对手强度、红牌和轮换信息加权。新版本改为双方独立计算，不再要求主客双方都必须有近期记录：

~~~text
R_form = n / (n + 3)

attack_effective = 1 + R_form × (attack_raw - 1)
defence_effective = 1 + R_form × (defence_raw - 1)

home_factor = sqrt(home_attack_effective × away_defence_effective)
away_factor = sqrt(away_attack_effective × home_defence_effective)

lambda_home = league_avg_home × [1 + w_form × (home_factor - 1)]
lambda_away = league_avg_away × [1 + w_form × (away_factor - 1)]

w_form = 0.55（普通联赛）
w_form = 0.45（杯赛）
~~~

每一个攻防信号单独按有效比赛数收缩；缺少一方近期数据时，该信号回到中性 1.0，但不会抹掉另一方已经存在的近期信息。杯赛近期 GF/GA 先向赛事均值收缩。对手修正层随后继续作用于这两个基础 λ。

## 5.5 独立残差 ML 层

对手修正后的 λ 作为 ML 的输入基准。ML 不替代 λ 引擎，也不修改 team_ratings。

- ml_base_lambda_h/a：对手修正后、ML 修正前的 λ。
- prematch_lambda_h/a：ML 修正后的赛前 λ。
- ML 训练使用比赛档案中的赛前 λ、赛事类别和完赛进球。
- 使用 Ridge 正则化和按比赛日期排序的训练/验证切分。
- 至少 100 场训练样本和 25 场后续验证样本；验证误差改善超过 1% 才启用。
- 启用后修正仍按样本量收缩，并将每侧 λ 的变化限制在 12%。

## 5.6 档案统计的用途与边界

team_feature_profiles 汇总射门、射正、进球、失球、控球和角球，供诊断与数据分析使用。当前 estimate_base_lambdas() 不把平均进球/失球和历史射正率再作为额外乘数叠加到 λ，避免与近期状态及 team_ratings 重复计算。
## 5.7 λ 边界

最终主队 λ 限制在 0.25–5.20，客队 λ 限制在 0.20–4.80。该边界用于数值保护，不代表真实进球的硬范围。

---

# 6. 负二项比分分布

函数：_negbin_pmf()

使用参数 λ 和 r 的负二项概率质量函数：

~~~text
P(X=k) =
 Γ(k+r) / (Γ(r) Γ(k+1))
 × (r / (r+λ))^r
 × (λ / (r+λ))^k
~~~

其中 k 是进球数，λ 是均值参数，r 控制离散程度。

该参数化下：

~~~text
E[X]   = λ
Var[X] = λ + λ²/r
~~~

r 越小，分布越分散；r 越大，分布越接近 Poisson。

## 6.1 r 的动态计算

先计算过度离散程度 phi：

~~~text
phi = clamp(
  0.06
  + competition_component
  + pace_component
  + openness_component
  + uncertainty_component,
  0.03,
  0.95
)

r = clamp(1 / phi, 1.05, 25.0)
~~~

默认离散参数仍由赛事基础离散程度、进球节奏、开放度和不确定性形成启发式 phi。新增数据库校准后，如果全局历史样本至少 20 场，则使用 35% 启发式 phi + 65% 历史残差 phi；联赛样本达到 20 场时优先使用联赛参数，否则回退全局参数。样本不足 20 场时不启用历史校准。历史 phi 从归档赛前 lambda 与最终进球残差估计，采用 0.03–0.95 截断。

---

# 7. Dixon–Coles 低比分修正

函数：dc_tau()

当前正式预测不应用 Dixon–Coles 修正。旧函数 dc_tau() 和公式仍保留作实验参考，但固定 rho=-0.10 已关闭，因为它会系统性抬高 0-0、1-1 的相对权重。只有未来从历史预测快照估计 rho 并完成时间切分样本外验证后，才考虑重新启用。

| 比分 | tau 修正 |
|---|---|
| 0-0 | 1 - λH × λA × rho |
| 0-1 | 1 + λH × rho |
| 1-0 | 1 + λA × rho |
| 1-1 | 1 - rho |
| 其他 | 1 |

当前 tau 在正式比分矩阵中固定为 1.0，即不进行低比分四格修正。

---

# 8. 五态比赛环境混合模型

函数：

- _compute_env_coupling_gamma()
- _build_match_env_states()
- _build_normalized_joint_mass()

五种环境：

| 环境 | 解释 |
|---|---|
| LOW | 低开放度、低比分环境 |
| BALANCED | 相对均衡环境 |
| OPEN_BOTH | 双方都更开放 |
| HOME_DOMINANT | 主队进攻环境占优 |
| AWAY_DOMINANT | 客队进攻环境占优 |

模型根据主客 λ、总 λ、开放度和 gamma 构造环境分数，再通过指数归一化得到权重：

~~~text
weight_i = exp(score_i / temperature)
           / sum(exp(score_j / temperature))
~~~

五态混合仍保留原有权重和倍率算法。当前赛前波胆矩阵暂时使用 PREMATCH_BASELINE（不叠加五态），以便先隔离并校准基础进球分布；滚球矩阵继续使用五态混合。该设计是对照基线，不代表已经证明单一分布优于五态模型。

gamma 由总预期进球、赛事离散程度、开放度和滚球比分状态等因素决定，并限制在 0.05–0.60。

---

## 8.1 DFIS 最可能比分（联合比分分布 argmax）

赛前“DFIS 最可能比分”直接取自模型的联合比分概率分布。它不是额外生成的一套概率，也不会修改 1X2、大小球或 BTTS 概率。

### 选择方法

1. `compute_outcome_and_matrix()` 构造双方进球的联合概率质量，并对当前模型支持范围内的比分进行归一化。
2. 模型当前对每一方保留 0–15 球的精确比分状态；8×8 主矩阵只负责展示 0–7 球，8 球及以上在尾部统计中汇总。
3. 从完整精确比分状态中直接选择概率最大的一个：

~~~text
score* = argmax_(h,a) P(H=h, A=a)
~~~

4. 不再先按主胜/平局/客胜筛选候选比分；不强制 BTTS；不根据 λ 总进球或净胜球中枢覆盖数学概率最高的比分。
5. 1X2 最高方向、方向差距和双方 λ 仍会显示，但只作解释信息，不参与精确比分的选择。

### 展示含义

- “DFIS 最可能比分”：完整联合比分分布中的 Top 1。
- “该比分在数学矩阵中的概率”：所选精确比分的原始联合概率。
- “1X2 最高方向领先第二项”：独立的胜平负方向差距，不代表精确比分必须属于该方向。
- 8×8 矩阵展示 0–7 球；若 Top 1 落在 8 球及以上，比分会在 Top 1 展示，尾部统计仍保留 8+ 汇总。

**边界说明：** 当前精确比分选择使用每队 0–15 球的模型支持范围；超过该范围的概率质量没有拆成单独精确比分。对于当前 λ 上限，这部分通常很小，但仍应在后续回测中监控。该 Top 1 是模型分布下概率最大的比分，不等于“高命中率保证”。

---

# 9. 滚球动态危险率模型

核心函数：

- compute_dynamic_hazard_lambdas()
- _hazard_rate_at_minute()
- classify_match_state()

滚球不是简单按剩余时间比例缩小赛前 λ。模型按比赛状态动态计算主客队每分钟进球危险率，并用 0.5 分钟步长递推比分状态。

## 9.1 危险率基本形式

单方基础危险率：

~~~text
base_rate = base_lambda / 90
~~~

对数危险率：

~~~text
log(hazard) =
  log(base_rate)
  + beta_l × lineup_and_card_features
  + beta_p × performance_features
  + beta_s × score_state_features
  + beta_t × tactical_features
  + beta_f × fatigue_features
  + lineup_adjustment
  + substitution_adjustment
~~~

当前系数：

| 系数 | 值 |
|---|---:|
| beta_l | 0.85 |
| beta_p | 0.80 |
| beta_s | 0.85 |
| beta_t | 0.80 |
| beta_f | 0.85 |

危险率通过指数函数恢复为正值，并限制数值范围。

## 9.2 比赛状态分类

模型综合比分差、控球、射门、阵容强度、比赛分钟和控场指标，分类：

- 平局、领先 1 球、领先 2 球以上、落后 1 球、落后 2 球以上。
- 主导、均衡或被动。
- 高节奏、正常节奏或降速。
- 高位压迫、中位防守或低位防守。
- 体能状态。
- 红牌人数状态。

状态标签包括领先控场降速、末段全线压上、落后强攻、低位防守承压、体能消耗明显等。

## 9.3 红牌修正

红牌状态：

- SELF_DOWN：当前视角球队少打一人。
- OPP_DOWN：对手少打一人。
- BOTH_DOWN：双方均有人被罚下。
- NONE：没有识别到红牌。

危险率特征：

~~~text
己方少打一人：l_feat = -0.34
对方少打一人：l_feat = +0.18
~~~

该特征再乘 beta_l = 0.85 进入对数危险率，因此是乘法风险修正，不是直接减去固定百分点。

当前没有完整的球员位置级红牌模型，也没有对被罚球员位置、阵型变化和具体战术反应进行完整模拟。

## 9.4 比分、场面与体能

当前危险率规则包括：

- 落后 1 球时增加追分方进球特征。
- 落后 2 球以上时也增加追分特征，但系数不同。
- 大比分领先且控场降速时降低领先方危险率。
- 领先但防守承压时调整进攻危险率。
- 对方低位防守时压低进攻方危险率。
- 对方末段全线压上时增加相应反击机会特征。
- 比赛进入后段后逐步增加体能因素。
- 阵容强度与 AI 换人系数进入危险率，但换人项权重较低并限幅。

这些是当前代码内的启发式规则，不是在线训练得到的系数。

## 9.5 滚球贝叶斯实时进攻后验

函数：update_bayesian_creation_state()

当前 v2 将实时进攻证据拆成两个独立后验，避免把“创造机会少”和“射门转化率高”混成一个指标。两组状态都写入 prediction_snapshots 的 `_dfis_meta`，无需新增数据库表。

### A. 机会创造：加权 Gamma-Poisson

双方分别使用：

```text
theta ~ Gamma(alpha0=2, beta0=2)
prior_mean = 1.0 proxy-xG / 90
```

每次快照只累计新增代理 xG；时间暴露量仅在该队射门数据可用时增加：

```text
alpha_t = alpha_(t-1) + reliability × delta_proxy_xG
beta_t  = beta_(t-1)  + reliability × observed_delta_minutes / 90

posterior_creation_rate = alpha_t / beta_t
creation_multiplier = clamp(posterior_creation_rate / 1.0, 0.80, 1.25)
```

数据可靠度按双方分别判断：射门和射正都存在时为 0.65，只有其中一项时为 0.35，两项都缺失时为 0。**缺失数据不会被解释为零机会，也不会继续稀释后验。** 每队单独保存最近处理分钟，避免一方数据缺失影响另一方。

代理 xG 仍由射正、非射正射门的固定权重估算，不是官方逐次射门 xG，也没有经过真实 xG 数据校准。进球射门从创造代理中剔除，避免同一进球被重复计入创造证据。

### B. 终结转化：Beta-Binomial

非点球进球作为成功，非进球射正作为未转化尝试。先验为：

```text
p_finish ~ Beta(alpha0=3, beta0=7)
prior_conversion_rate = 30%
reliability = 0.35
```

根据累计非点球进球数和非点球射正数计算后验。点球进球不参与该转化率，避免把点球转化混入普通射门表现。比赛事件与统计数据可能不同步，因此模型保存累计计数：如果射正统计先到、进球事件后到，会重新分类成功/失败；如果进球事件先到、射正统计后到，也不会把同一脚射门重复计数。

```text
effective_sot = max(total_sot - total_penalty_goals, total_non_penalty_goals)
successes = total_non_penalty_goals
failures = max(0, effective_sot - successes)

alpha_finish = 3 + 0.35 × successes
beta_finish  = 7 + 0.35 × failures
posterior_conversion = alpha_finish / (alpha_finish + beta_finish)

finishing_multiplier =
    clamp((posterior_conversion / 0.30)^0.35, 0.94, 1.06)
```

该指标只表示本场射正转化表现，不代表真实射门质量，也不能单独证明球队长期终结能力。

### C. 进入未来进球危险率的综合修正

创造能力仍占主导，终结转化只作为较小的独立修正：

```text
attack_multiplier =
    exp(0.75 × ln(creation_multiplier)
      + 0.25 × ln(finishing_multiplier))
```

综合修正进入滚球未来进球危险率；创造强度、创造修正、转化率和综合修正分别保存在快照中。已发生比分仍由比分状态模型单独处理，不会把进球再次加入机会创造后验。

### 当前边界

1. 机会创造代理仍然粗糙，无法替代官方逐次射门 xG；射正转化率也不包含完整射门质量。
2. 单场后验不能完全区分球队自身攻击能力与对手防守质量。
3. 防守抵抗目前通过对手一侧的机会创造观测间接反映，尚未建立独立防守潜变量。
4. v2 是结构和数据处理优化，不代表已经证明准确率提升。需要按比赛时间做样本外回测，比较 log loss、Brier、进球 MAE 和分概率区间校准，再决定是否保留当前先验和 75%/25% 权重。
5. 该更新仅影响滚球危险率；不改变赛前 λ、赛后球队长期评级或已发生比分。

## 9.6 0.5 分钟竞争危险率递推

每个时间步：

1. 根据当前比分和比赛状态计算主队危险率。
2. 计算客队危险率。
3. 以双方危险率决定该步进球事件的概率和方向。
4. 把概率质量转移到新的比分状态。
5. 根据新比分重新分类领先、落后或平局状态。
6. 继续递推到预计比赛结束。
7. 从最终联合比分分布计算双方剩余进球期望 lambda_h_rem 和 lambda_a_rem；显示 λ 与比分矩阵使用同一份概率分布，避免独立截断造成数值不一致。
8. 直接从联合比分分布汇总最终比分矩阵、胜平负和 8+ 进球尾部概率，不再把两个期望 λ 重新拟合成独立负二项分布。

常规 90 分钟结束前保留 1.5 分钟平均补时预期；进入补时后按当前时钟估算剩余时间，并有上限。

联合状态分布按完整的主客进球增量保存；每个时间步根据假设比分重新计算状态和危险率。最终矩阵直接来自递推结果，而不是仅由两个剩余 λ 重建。剩余 λ 作为该联合分布的边际期望保留，用于展示和诊断。

**验证边界：** 该递推仍是 0.5 分钟离散近似，危险率权重和补时假设尚需使用历史滚球快照进行样本外回测；源码实现不等于已证明预测准确率提升。

---

# 10. 阵容、轮换与球员代理评分

## 10.1 轮换识别

compute_team_lineup_rotation() 会从历史比赛快照中寻找球队此前首发，统计常用首发、当前首发重合、轮换人数、进入和离开首发的球员。历史样本不足时，可信度降低。

## 10.2 PlayerProfile 字段

当前内部球员代理档案包含：

- attack：进攻
- defense：防守
- creation：创造
- finishing：终结
- progression：推进
- fitness：体能
- position_fit：位置适配
- core_tier：常用主力层级

默认基础能力值为 0.72，体能和位置适配等字段有默认值。球队评级也会参与代理评分构造。

进攻角色的评分权重：

~~~text
0.34 × attack
+ 0.32 × finishing
+ 0.22 × creation
+ 0.12 × progression
~~~

防守角色：

~~~text
0.52 × defense
+ 0.24 × progression
+ 0.14 × creation
+ 0.10 × attack
~~~

评分还会乘以体能、位置适配和核心层级修正，最终限制在 0.35–1.45。

这些是系统内部启发式阵容指标，不是官方球员评分，也不是完整球员能力数据库。

## 10.3 阵容强度

系统根据首发、替补、换人事件和历史常用首发估算：

- 总体阵容强度
- 进攻指数
- 创造指数
- 终结指数
- 防守指数
- 推进指数
- 平均体能
- 常用主力首发人数
- 相对基线的变化

阵容修正进入 λ 时使用对数尺度，并按数据可信度缩放和限幅。

## 10.4 AI 换人评估

新换人事件可交由 Gemini 辅助评价。修正系数限制在 0.90–1.10，并以低权重进入危险率，避免与本地阵容指标重复放大。

---

# 11. 比赛状态、控场、开放度与不确定性

## 11.1 控场质量

estimate_leading_team_control_quality() 使用射门、射正率、控球、角球、扑救、代理 xG 和比分差，估计：

- D_t：防守承压程度
- C_t：反击威胁
- Q_t：对手机会质量
- SPD：比分与场面表现偏离
- is_fragile_lead：是否属于脆弱领先

这些是 DFIS 派生特征，不是数据源直接提供的官方统计。

## 11.2 开放度

estimate_match_openness_and_uncertainty() 使用双方近期 GF/GA、进攻水平、防守风险、射门节奏、射正率和赛事类型，形成 0–1 区间开放度。

开放度参与五态环境权重和负二项离散参数计算。

## 11.3 不确定性

当前不确定性组合考虑：

- 球队评级样本数不足。
- 首发轮换规模。
- 可识别伤停数量。
- 红牌状态。
- 杯赛环境。

结果限制在 0.08–0.95。它是内部风险特征，不是经过严格校准的概率置信区间。

---

# 12. 代理 xG、大小球和 BTTS

## 12.1 代理 xG

compute_incremental_proxy_xg() 根据新增射门和射正统计增量估算：

~~~text
proxy_xG_increment =
  effective_shots_on_target × 0.105
  + non_shots_on_target × 0.018
~~~

随后乘以轻微比赛时间因子，限制单次增量和累计值。

当前实现不把角球直接当作 xG，也不使用实际进球数反向抬高代理 xG，以减少目标泄漏。点球机会质量还不是完整的独立模型。

必须标记为 DFIS proxy xG，不能称为 ESPN 官方 xG。

## 12.2 大小球

由比分联合分布求和：

~~~text
P(Over 2.5) = sum P(h,a), where h+a >= 3
P(Under 2.5) = 1 - P(Over 2.5)
~~~

当前实现包含 0.5、1.5、2.5、3.5、4.5 等总进球门槛。

## 12.3 双方进球 BTTS

~~~text
P(BTTS Yes) = sum P(h,a), h >= 1 and a >= 1
P(BTTS No)  = 1 - P(BTTS Yes)
~~~

滚球阶段还会计算从当前比分到终场的剩余进球相关概率。

---

# 13. Gemini AI 分析

## 13.1 AI 负责什么

Gemini 用于生成：

- 赛前基本面分析
- 伤停和备战情报分析
- 首发与轮换解读
- 中场复盘
- 比赛关键事件解读
- 换人影响辅助分析
- 赛后复盘

AI 接收后端提供的球队、比赛、事件、技术统计、近期状态、阵容和当前概率，再输出文字内容。

## 13.2 结构化输出

后端解析四个区块：

| 区块 | 内容 |
|---|---|
| ===LONG=== | 详细分析 |
| ===SHORT=== | 简短摘要 |
| ===SUB=== | 换人点评 |
| ===MOD=== | 量化修正参数 |

MOD 可包含 home_mod、away_mod、total_goals_mod。只在赛前初始、赛前 6 小时、赛前情报和首发等指定阶段读取并应用。之后由本地代码重新计算概率。

## 13.3 降级机制

代码配置 Gemini 主模型和备用模型，并包含重试和兜底路径。联网搜索异常时可能尝试非联网调用；模型仍不可用时可能回退到结构化兜底内容。

ai_enabled 只代表环境中配置了 API Key，不保证每一次调用成功。具体快照应检查 _dfis_meta.ai_status。

联网情报不能被理解为抓取了所有新闻、发布会和伤停信息。信息覆盖依赖第三方服务、当次搜索结果和数据可用性。

---

# 14. 赛后球队评级学习

核心函数：

- persist_learned_match()
- compute_updated_ratings_pair()
- _continuous_learning_rate()

## 14.1 学习前提

需要：

1. 比赛状态为 FINISHED。
2. 能读取主客队名称。
3. 能找到有效赛前 λ 快照。
4. 能读取最终比分。
5. 射门和射正过程数据是可选项。

如果没有有效赛前 λ，当前评级学习函数会跳过；比赛档案归档仍可单独尝试。

## 14.2 学习率

~~~text
lr(n) = 0.035 + (0.11 - 0.035) / (1 + n / 8)
~~~

n 为该队此前学习场次。样本少时学习率较高，样本增加后单场影响逐渐降低。范围约为 0.035–0.11。

这是一种启发式连续学习率，不是神经网络训练，也不是贝叶斯后验更新。

## 14.3 进球误差

主客队分别计算：

~~~text
variance = expected + dispersion × expected²
z = (actual - expected) / sqrt(variance)
~~~

z 限制在 -2.5 到 +2.5，降低极端比分的单场冲击。

## 14.4 射门过程辅助信号

射门数至少 5 时计算：

~~~text
accuracy = shots_on_target / shots
reliability = clamp(shots / (shots + 20), 0, 0.5)

process_signal =
  clamp((accuracy - 0.30) / 0.20, -1.5, 1.5)
  × reliability
~~~

最终：

~~~text
z_final = clamp(
  0.85 × goal_error_z + 0.15 × process_signal,
  -2.5,
  2.5
)
~~~

过程信号只占 15%，并按射门样本量收缩，不能取代实际进球误差。

## 14.5 攻防评级更新

主队进攻：

~~~text
new_home_attack =
  old_home_attack × (1 + 0.55 × lr_home × z_home)
~~~

客队防守失球倾向：

~~~text
new_away_defense_weakness =
  old_away_defense_weakness × (1 + 0.45 × lr_away × z_home)
~~~

客队进攻：

~~~text
new_away_attack =
  old_away_attack × (1 + 0.55 × lr_away × z_away)
~~~

主队防守失球倾向：

~~~text
new_home_defense_weakness =
  old_home_defense_weakness × (1 + 0.45 × lr_home × z_away)
~~~

评级限制在 0.55–1.85。

注意 defense_weakness 越高，表示失球倾向越高，而不是防守越强。

## 14.6 赛事和红牌学习权重

普通联赛学习权重为 1.0；欧战低于 1.0；杯赛采用更低权重，杯赛初始权重为 0.45。

若检测到红牌，学习影响再乘 0.50，降低红牌对常态球队实力估计的干扰。

## 14.7 持久化顺序与幂等保护

1. 检查 FINISHED，并保存比赛特征档案。
2. 读取赛前 λ、终场比分和当前球队评级。
3. 计算双方候选新评级。
4. 调用数据库函数 `dfis_commit_match_learning`。
5. 函数锁定比赛行，检查 `is_learned`，并锁定双方球队评级。
6. 检查球队当前 `matches_learned` 是否仍等于本次计算使用的旧样本数。
7. 在同一数据库事务中写入双方评级、逐场学习账本，并将比赛标记为已学习。

重复请求同一场比赛会返回 `already_learned`，不会再次增加评级。若其他任务先更新了球队评级，会返回 `stale_rating_state`，本场本轮不写入，下一轮重新读取评级后再计算。评级、学习账本或比赛标记任一步失败，整个事务回滚。数据库函数还使用按球队名称排序的事务级 advisory lock，覆盖尚未创建评级行的新球队，降低并发覆盖风险。

这项保护依赖数据库迁移 `20261212_atomic_match_learning.sql` 已执行；迁移会创建 `match_learning_ledger`，每场新学习比赛保留一条唯一记录，包含赛前样本数、更新后双方评级和算法版本。未执行迁移时，新的后端调用会失败并保留未学习状态，不会回退到旧的非原子写入方式。历史上已经标记 `is_learned=true` 的比赛不会自动补造账本记录。



## 14.8 避免重复使用历史进球信号

`team_ratings` 已经通过赛前 λ 与最终进球误差学习球队攻防；近期状态也包含近期进球和失球。历史档案中的球队平均进球/失球仍然保留，用于诊断和未来训练数据，但不再作为第三个独立乘数叠加到 λ。这样避免相同比赛结果被多层重复加权。

档案中的射门、射正、控球、角球和代理 xG 继续保存；它们不因这次调整而自动获得新的 λ 权重。


## 14.9 独立残差机器学习引擎

新增 `ml_engine.py`，与 `team_ratings` 赛后评级引擎隔离：

- 赛后评级引擎只更新球队 attack_strength / defense_weakness。
- ML 引擎只学习赛前 λ 与最终进球之间的标准化残差，不写入 team_ratings。
- ML 特征仅使用未经过 ML 修正的赛前 λ 与赛事类别；训练目标使用完赛进球。档案同时保留最终赛前 λ 和 ML 修正前 λ，避免模型把自己的修正重复学回去。
- 使用 Ridge 正则化和按比赛时间排序的训练/验证切分。
- 至少 100 场训练样本和 25 场后续验证样本；验证集误差没有至少 1% 改善时，ML 保持关闭。
- 启用后，残差修正按样本量收缩，并限制每队 λ 修正幅度不超过 12%。
- ML 模型从当前学习 epoch 的比赛档案重新训练；比赛档案以 match_id 唯一，重复归档不会复制样本。

ML 是辅助残差层，不是第二套球队实力评级。它不会直接修改球队长期评级。训练样本不足、数据不可用或验证不改善时，预测继续使用原有 λ。

## 14.10 从新学习纪元开始

迁移 `20261212_fresh_start_residual_ml.sql` 创建唯一学习纪元时间，并在首次创建纪元时将 `team_ratings` 重置为空（球队预测从中性评级 1.0 开始）。旧比赛和旧档案保留用于审计，但：
- 不会进入新纪元的 ML 训练集；
- 不会进入近期状态计算；
- `/learn-bootstrap` 只补学新纪元开始后的完赛比赛。

迁移重复执行不会再次清空评级。新纪元起点以数据库中的 `dfis_learning_control.learning_started_at` 为准，而不是应用服务器部署时间。


---

# 15. 比赛档案与球队长期特征

## 15.1 match_feature_archive

每场比赛以 match_id 为主键，使用 upsert 保存：

- 比赛日期、联赛、主客队
- 主客队射门、射正、射正率
- 主客队控球、角球
- 主客队进球
- 代理 xG
- 红牌信息
- 可用的赛前最终 λ 和 ML 修正前 λ
- 对手修正前基础 λ、对手修正后 λ、修正系数和模型版本
- 可用的赛前胜平负概率
- 来源标记和更新时间

原始档案保留在数据库，不需要每次巡检都下载全部比赛。

## 15.2 team_feature_profiles

这是从档案表聚合出的数据库视图，按球队统计：

- matches_count
- accuracy_count
- avg_shots
- avg_sot
- avg_shot_accuracy
- avg_goals
- avg_conceded
- avg_possession
- avg_corners

后端读取汇总视图用于诊断；历史进球聚合不再直接叠加到下一场 λ。新残差 ML 使用独立学习纪元内的赛前 λ 与最终进球进行训练。

## 15.3 缺失值

如果没有最终技术统计，对应字段保持 NULL 或缺失，不伪造为 0。

## 15.4 不同数据表的作用

| 对象 | 用途 |
|---|---|
| matches_history | 比赛主记录、赛果、状态、AI 修正系数、学习标记 |
| prediction_snapshots | 各阶段概率、比分矩阵、时间、模型元数据 |
| team_ratings | 球队动态攻防乘数 |
| match_feature_archive | 每场完赛比赛的特征档案 |
| team_feature_profiles | 从档案汇总出的球队长期统计视图 |

---

# 16. 前端功能

当前 index.html 页面包括：

- 比赛列表和比赛状态。
- 单场比赛详情。
- 主胜、平局、客胜概率。
- 预期进球 λ 和进球市场数据。
- 8×8 比分矩阵和 8+ 尾部信息。
- 胜平负概率走势图。
- 比赛事件时间轴。
- 当前比分与比赛时钟。
- 控球、射门、射正、角球、犯规、越位、扑救、黄牌、红牌等数据（数据源提供时显示）。
- 首发、替补、阵容强度和轮换信息。
- AI 赛前、赛中、中场和赛后分析。
- 历史交锋模块。
- 概率走势图缩放、拖动、双指缩放和展开。
- 普通刷新与手动强制刷新状态的视觉区分。

## 16.1 历史交锋范围

历史交锋模块只从 DFIS 自己已保存的比赛记录中筛选双方此前完赛比赛，统计主队胜、平、客队胜并展示最近记录。它不是完整的外部历史交锋数据库；没有记录时显示空状态。

## 16.2 页面刷新与后台巡检不是一回事

页面每分钟重新读取数据库并更新显示，不等于后端每分钟执行 /tick。页面刷新本身不会自动触发 ESPN 采集、Gemini 分析或赛后学习。

---

# 17. /tick 自动巡检和自动学习条件

## 17.1 /tick 的工作

调用 GET /tick 或 POST /tick 时：

1. 读取 Supabase 已有比赛、快照、评级和球队特征。
2. 查询当前日期及未来两天的日期窗口。
3. 并发读取配置联赛的 ESPN scoreboard。
4. 遍历赛事并执行单场更新。
5. 根据赛前、首发、中场、关键事件、阶段性滚球和完赛状态判断是否更新。
6. 保存预测快照和比赛主记录。
7. 对仍在进行的比赛，每次 /tick 都会独立刷新 ESPN 实时技术统计，并原位更新最新快照的统计元数据（控球率、射门、射正、角球、犯规、越位、扑救、黄红牌等）。
8. 实时统计原位更新不会新增预测快照，不触发贝叶斯证据累加，也不重新计算 8×8 比分矩阵或胜平负概率。
9. 识别到 FINISHED 时调用归档和评级学习函数。

## 17.2 自动赛后学习的条件

赛后学习调用链已经写在单场更新代码中。若 ESPN 返回完赛状态，且该比赛进入完赛更新路径，代码会调用 persist_learned_match()。

但必须同时满足：

- 后端服务运行正常。
- 外部调度器持续请求 /tick。
- ESPN scoreboard 能返回该比赛。
- 赛事状态被正确识别为 FINISHED。
- 该场有可用赛前 λ 快照。
- Supabase 表结构、RLS 和 service role 权限正确。
- 评级写入和 is_learned 标记成功。

## 17.3 本仓库没有内置定时器

本仓库只提供 /tick 接口，没有在 app.py 中创建常驻后台定时循环，也不会自动创建 Render Cron Job。

需要在 Render Cron Job、外部 cron 服务或其他调度平台中配置周期请求。若希望实时技术统计每分钟更新，应将 /tick 调度为每分钟执行一次（页面读取数据库的轮询不能替代后端 /tick）。例如：

~~~text
https://YOUR-RENDER-SERVICE.onrender.com/tick
~~~

先手动调用确认 JSON：

- status
- matches_scanned
- triggered_count
- events
- errors

不能只凭 HTTP 200 判断巡检成功，还要看响应 JSON 和后端日志。

## 17.4 赛后到下一场的路径

~~~text
外部定时器
   |
   v
请求 /tick
   |
   v
ESPN 返回 FINISHED
   |
   v
保存终场快照
   |
   v
persist_match_feature_archive()
   |
   v
persist_learned_match()
   |
   +--> 读取赛前 λ 和终场比分
   +--> 更新主客队攻防评级
   +--> dfis_commit_match_learning() 原子事务
        +--> 检查重复学习与评级版本
        +--> 写入双方评级和 match_learning_ledger
        +--> 标记 is_learned = true
   |
   v
下一次巡检重新读取球队评级
   |
   v
下一场 estimate_base_lambdas() 使用新评级
~~~

因此，代码已经具备赛后自动学习调用链；实际持续自动运行取决于外部调度器、数据源和数据库权限。

---

# 18. 数据库结构与迁移

### 18.1 球队身份与赛季级别登记（4.3.0）

- ESPN 球队 ID 按 `provider + competition namespace + external team ID` 绑定；同一个数字 ID 出现在不同赛事命名空间时，不会被视为同一支球队。
- 已有规范名称和经过审核的别名可关联到既有球队；未知队名仅创建 `provisional` 身份，不使用模糊匹配。
- `team_season_memberships` 按球队和欧洲赛季保存国内联赛级别、证据来源、有效日期与观测时间。升降级产生新赛季记录，历史赛季不会被覆盖。
- 国内联赛实际赛程才是级别证据；欧战和杯赛不会被错误写成国内联赛级别。
- 登记失败是 best-effort，不阻塞赛程、预测或既有赛后学习。
- 目前自动抓取的赛事范围仍由 `SCHEDULED_LEAGUES` 控制；自动身份登记不等于自动发现并订阅所有全球新赛事。

新增迁移文件：

supabase/migrations/20261211_match_feature_archive.sql
supabase/migrations/20261211_scoreline_calibration.sql
supabase/migrations/20261212_atomic_match_learning.sql
supabase/migrations/20261212_fresh_start_residual_ml.sql

执行相应迁移会创建或更新：

- public.match_feature_archive
- public.team_feature_profiles
- public.scoreline_calibration_profiles
- 日期、主队、客队索引
- service_role 对档案表的写权限和视图读取权限
- public.dfis_commit_match_learning 原子学习事务函数
- public.match_learning_ledger 逐场学习账本

档案表核心结构：

~~~sql
CREATE TABLE IF NOT EXISTS public.match_feature_archive (
  match_id text PRIMARY KEY,
  match_date timestamptz,
  league text,
  home_team text NOT NULL,
  away_team text NOT NULL,
  feature_data jsonb NOT NULL DEFAULT '{}'::jsonb,
  source text NOT NULL DEFAULT 'DFIS_final_snapshot',
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);
~~~

完整 SQL 以仓库迁移文件为准。**部署新版本 app.py 前，必须先在 Supabase SQL Editor 执行 `20261212_atomic_match_learning.sql`。**

## 18.1 team_ratings 权限

后端需要 service role 读取、插入和更新 team_ratings。曾出现过 403 权限问题，可按实际数据库策略检查并执行：

~~~sql
GRANT SELECT, INSERT, UPDATE
ON TABLE public.team_ratings
TO service_role;
~~~

不要把 service role key 放入前端或公开仓库。

## 18.2 Bootstrap 历史补档

POST /learn-bootstrap 用于历史完赛比赛的档案补齐和未学习比赛的评级补学。

它会：

1. 读取后端当前加载到的完赛比赛。
2. 尝试为这些比赛补建档案。
3. 找出尚未标记学习的完赛比赛。
4. 按比赛日期排序处理。
5. 更新球队评级并标记学习状态。
6. 返回成功数、失败数、归档数和详情。

Bootstrap 是历史初始化/补齐工具，不是定时器。不要每分钟反复调用。当前历史加载存在数量边界，不能据此声称整个数据库无限历史均已扫描。应通过 SQL 核验实际行数。

---

# 19. 环境变量和部署

## 19.1 环境变量

| 变量 | 必填 | 说明 |
|---|---|---|
| SUPABASE_URL | 是 | Supabase 项目 URL |
| SUPABASE_SERVICE_KEY | 强烈建议 | Supabase service role key |
| SUPABASE_KEY | 备用 | 未配置 service key 时使用 |
| GEMINI_API_KEY | AI 功能需要 | Gemini API Key；缺少时使用降级逻辑 |

service role key 具有较高数据库权限，只能放在 Render 等后端环境变量中。禁止提交到 Git、放进 index.html 或浏览器端。

## 19.2 本地安装

~~~bash
pip install fastapi uvicorn httpx
~~~

## 19.3 启动

~~~bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
~~~

- 健康检查：http://127.0.0.1:8000/health
- API 文档：http://127.0.0.1:8000/docs

## 19.4 Render

Web Service 启动命令：

~~~bash
uvicorn app:app --host 0.0.0.0 --port $PORT
~~~

在 Render 环境变量中配置 Supabase 和 Gemini 凭证。部署成功后检查 /health、/docs，并手动调用 /tick。

若要持续巡检，需要另行创建 Cron Job 或外部定时任务；Web Service 部署不会自动创建 Cron Job。

---

# 20. API 文档

## 20.1 健康检查

GET / 或 GET /health

返回服务状态、AI 是否启用、版本和 UTC 时间等信息。健康检查正常不代表 ESPN、Gemini 和 Supabase 的每项外部服务都正常。

## 20.2 批量巡检

GET /tick 或 POST /tick

主要返回：

| 字段 | 含义 |
|---|---|
| status | 本次巡检状态 |
| time | UTC 时间 |
| matches_scanned | 扫描赛事数 |
| triggered_count | 触发更新数 |
| events | 各场更新结果 |
| errors | 错误列表 |

## 20.3 单场强制刷新

GET /force-match/{match_id} 或 POST /force-match/{match_id}

mode 支持：

| mode | 用途 |
|---|---|
| AUTO | 按比赛状态自动选择 |
| PREMATCH_INITIAL | 赛前初始分析 |
| PREMATCH_6H | 赛前 6 小时情报 |
| PREMATCH_INTEL | 赛前情报与伤停 |
| LINEUP | 官方首发分析 |
| HALFTIME | 中场复盘 |
| FULLTIME | 赛后复盘 |
| LIVE_TICK | 滚球分析 |

示例：

~~~bash
curl -X POST "https://YOUR-SERVICE.onrender.com/force-match/espn_123456?mode=PREMATCH_INTEL"
~~~

强制刷新会生成手动触发快照，不等于自动调度，也不应默认纳入严格自动预测样本。

## 20.4 历史补学

POST /learn-bootstrap

返回字段包括：

- newly_learned_count
- failed_learning_count
- archived_finished_matches
- archive_errors
- total_teams_in_ratings
- details

不要为了日常检查反复执行 Bootstrap。优先使用只读 SQL 核验数据库。

## 20.5 ML 状态检查

GET `/ml-status` 返回当前学习纪元、评级球队数量、ML 样本数、时间切分验证结果和模型启用状态。ML 未通过验证时 `enabled=false`，正式预测不会应用 ML 修正。

## 20.6 通用回测评估

GET /evaluate-backtest 或 POST /evaluate-backtest

当前接口计算已加载完赛比赛和快照中的评估指标，涉及 Brier、Log Loss、进球误差 MAE、概率校准分桶，以及部分滚球/换人评估数据。结果受当前加载的历史样本、快照质量和样本口径影响，不自动构成严格的时间切分样本外测试。

## 20.7 对手修正专项诊断

GET /evaluate-opponent-matchup

从 match_feature_archive 读取当前学习纪元内的比赛，只评估包含 DFIS-feature-archive-v3-conservative-matchup 赛前档案的比赛。对每场比赛使用当时存下来的基础 λ、对手修正后（ML 之前）的 λ 和终场进球，比较：

- λ MAE、RMSE 和平均偏差。
- Poisson 均值 NLL 诊断值。
- 总体改善幅度和联赛分组结果。
- 有效样本数、日期范围及被排除档案数量。

该接口只读，不修改球队评级、修正权重或 ML 参数。样本不足 30 场时明确返回样本不足。Poisson NLL 只是 λ 均值的辅助诊断，不代表生产环境的负二项比分分布完整似然。该专项诊断也不是从头重建所有历史时点评级的完整 rolling-origin 回测。
# 21. 回测与验证

不能因为模型在某几场比赛中命中，或球队评级已经更新，就宣称模型准确率提高。

## 21.1 当前评估指标

- Brier Score
- Log Loss
- 进球期望 MAE / RMSE / 预测偏差
- 对手修正前后 λ 专项对照（/evaluate-opponent-matchup）
- 概率校准分桶
- 胜平负分项校准
- 部分滚球预测评估
- 部分换人影响评估

多分类 Brier：

~~~text
Brier = (1/N) × Σ_i Σ_k (p_ik - y_ik)^2
~~~

Log Loss：

~~~text
LogLoss = -(1/N) × Σ_i log(p_i,actual)
~~~

MAE：

~~~text
MAE = (1/N) × Σ_i |prediction_i - actual_i|
~~~

## 21.2 正确的样本外验证

1. 按比赛时间排序。
2. 只用时间 T 之前的比赛更新球队评级。
3. 使用 T 时点可获得的数据预测 T 之后的比赛。
4. 不允许赛后数据进入赛前特征。
5. 固定测试比赛集合比较不同模型版本。
6. 分联赛、赛季、主客场、样本量和比赛阶段报告误差。
7. 同时看 Brier、Log Loss、MAE 和校准，不只看命中率。

## 21.3 当前不能声称的结论

目前不能仅凭代码实现或 Bootstrap 成功就声称：

- 胜平负命中率已经提高。
- 波胆命中率已经提高。
- λ 已经更接近真实进球。
- 红牌模型已经通过历史验证。
- 五态混合模型优于单一分布。
- AI 情报修正具有稳定正收益。

这些都需要独立样本外实验支持。

---

# 22. 限制、未实现项目与排错

## 22.1 已知限制

1. **定时器：** 仓库提供 /tick，但没有内置常驻调度器。
2. **学习账本：** 球队评级已有原子 ledger；ML 样本以 match_feature_archive 的 match_id 唯一键去重，尚无独立 ML 样本账本。
3. **Bootstrap 加载边界：** 只处理后端当前加载到的比赛与快照，不保证无上限扫描整个数据库。
4. **数据覆盖：** ESPN 对不同赛事和字段的覆盖不一致。
5. **官方 xG：** 当前是代理 xG。
6. **球员能力：** PlayerProfile 是启发式代理评分，不是完整球员能力数据库。
7. **红牌：** 没有完整位置级和阵型级模拟。
8. **点球：** 不是完整机会质量模型。
9. **比分分布：** 负二项、环境混合和 Dixon–Coles 参数仍需样本外校准。
10. **滚球一致性：** 危险率递推与最终比分矩阵需要专门一致性测试。
11. **AI 情报：** 搜索和新闻依赖第三方服务，不能保证覆盖全部公开信息。
12. **回测口径：** 当前接口不是完整研究级回测框架，必须防止时间泄漏。
13. **自动调参：** 当前没有自动寻优流程。
14. **数据库权限：** RLS、GRANT 或 schema 不匹配可能导致写入失败。
15. **准确率：** 任何模型升级都必须在样本外数据中验证。

## 22.2 尚未实现、不能当成现成功能的方向

- 自动结构化抓取所有教练发布会全文。
- 完整伤病数据库和球员预计复出模型。
- 逐球员真实能力、位置和战术角色数据库。
- ML 模型的独立持久化版本注册与回滚界面（当前每次巡检从新纪元档案重训）。
- 自动识别并修复缺失历史比赛。
- 全量联赛和历史赛季数据仓库。
- 自动超参数寻优与模型版本比较平台。
- 经校准的概率置信区间。
- 完整天气、裁判、旅行疲劳和赛程密度特征模型。
- 完整阵型识别和红牌后战术重建。

## 22.3 /health 正常但比赛没有更新

检查：

1. /tick 是否真的被调用。
2. matches_scanned 是否大于 0。
3. errors 是否包含 ESPN 请求失败。
4. 目标比赛是否属于代码配置的赛事。
5. ESPN 是否已更新比赛状态。

## 22.4 AI 分析变短或退化

检查 GEMINI_API_KEY、快照元数据中的 _dfis_meta.ai_status，以及 Gemini 是否限流、超时或接口异常。

## 22.5 赛后没有学习

检查：

1. matches_history.status 是否为 FINISHED。
2. matches_history.is_learned 是否为 true。
3. 是否存在可用赛前 λ 快照。
4. team_ratings 是否允许 service role SELECT、INSERT、UPDATE。
5. Render 日志是否有持久化错误。
6. /tick 是否扫描到该比赛。

## 22.6 检查球队评级

~~~sql
SELECT COUNT(*) AS rated_teams,
       SUM(matches_learned) AS total_team_match_updates
FROM public.team_ratings;

SELECT team_name, league, attack_strength, defense_weakness,
       matches_learned, updated_at
FROM public.team_ratings
ORDER BY matches_learned DESC, updated_at DESC
LIMIT 30;
~~~

## 22.7 检查完赛学习标记

~~~sql
SELECT COUNT(*) AS finished_matches,
       COUNT(*) FILTER (WHERE is_learned = true) AS learned_matches,
       COUNT(*) FILTER (
         WHERE is_learned = false OR is_learned IS NULL
       ) AS not_learned_matches
FROM public.matches_history
WHERE status = 'FINISHED';
~~~

## 22.8 检查比赛档案和球队汇总

~~~sql
SELECT COUNT(*) AS archived_matches
FROM public.match_feature_archive;

SELECT team_name, matches_count, accuracy_count,
       avg_shots, avg_sot, avg_shot_accuracy,
       avg_goals, avg_conceded
FROM public.team_feature_profiles
ORDER BY matches_count DESC
LIMIT 30;
~~~

## 22.9 403 或写入失败

检查 Render 环境变量中的 Supabase URL 和 service role key、RLS 策略、表级 GRANT、数据库字段名和类型是否与代码 payload 一致。

---

# DFIS 项目原则

- 每个概率都应能追溯到输入和公式。
- 观测数据、估算数据和缺失数据必须区分。
- AI 文字不能冒充数学模型输出。
- 历史学习成功不能冒充准确率提升。
- 未实现功能必须明确标注，不包装成已上线能力。
- 所有模型升级都应经过时间切分样本外验证。

**预测是概率，不是承诺；持续学习是参数更新机制，不是准确率保证。**


## 5.8 赛前比赛情景校准（v4.0）

新增 `match_context.py`，只使用当前已经读取的比赛历史与 `team_feature_profiles`，不引入虚构数据：

- **赛程疲劳**：从 `matches_history` 找到目标比赛前双方最近的已完赛场次，计算休息天数与过去 7 天比赛数。休息时间不足或 7 天内至少 3 场时，对该队进攻 λ 施加有限折扣；缺少记录时保持中性。
- **进攻活动度代理**：使用球队档案中的场均射门、射正和控球率，样本至少 8 场且有足够对照球队时才启用；按样本量收缩，最终单侧修正限制在约 ±3.5%。这是进攻活动度代理，不是完整战术风格识别。
- **首发与替补**：沿用既有 `calculate_live_lineup_strength` 和 `_lineup_log_rate_adjustment`，赛前阵容确认后对 λ 作阵容强度修正；不重复叠加到新情景模块。
- **主客场表现**：近期状态已有同场地属性加权；当前尚未建立独立、充分样本的主场/客场长期攻防评级。
- **比赛重要性**：当前已接入数据没有可靠的实时积分榜、争冠/保级/晋级情景字段，因此不猜测重要性，不对 λ 作虚假修正。

所有新情景因子均记录在赛前 `pre_match_context` 中，缺失数据回到中性值。新增修正是保守启发式，必须继续通过按时间切分的历史回测验证，不能仅凭单场结果认定提高了准确率。


### Official lineup-conditioned pre-match calibration (v4.1)
- Existing ESPN roster extraction supplies confirmed starting XI and bench names/positions; these are now passed into pre-match lambda calibration before the forecast is generated.
- Starting-XI attack, creation, finishing, progression and defence indices are compared with the recent frequent-starter reference. The opponent defensive index adjusts the scoring side. Bench quality is stored separately and contributes only a small depth adjustment; rotation count is retained as a feature/diagnostic and is not double-counted as another penalty.
- Missing or unconfirmed lineups remain neutral. Player-level ability is still a conservative position/frequency proxy, not verified player performance data.
- Full prematch lineup/schedule/style context is stored inside the immutable opponent matchup archive. Residual ridge training now receives lineup, bench, rest and schedule-density features, and remains gated by chronological out-of-sample validation.
- Live substitution-aware lineup strength remains a separate in-play calculation. Match importance remains neutral until a reliable standings/qualification data source is available.


## 16.3 Cup competition round labels (V4.01)

- The fixture list reads the optional `round_label` field from `matches_history` and separates fixtures by competition plus explicit round when a label is available.
- Round metadata is parsed from supported ESPN event competition fields (including explicit round/stage properties and competition notes) for all currently scheduled cup-style competitions: UEFA Champions League, UEFA Europa League, UEFA Conference League, FA Cup, EFL Cup, Copa del Rey, Coppa Italia, DFB-Pokal and Coupe de France.
- Known round names are normalized to Chinese labels such as 64强、32强、16强、8强、半决赛、决赛、资格赛、小组赛、联赛阶段 and 淘汰赛附加赛. First/second-leg information is appended only when explicitly supplied.
- DFIS never infers a round from a fixture date, team count or tournament format. If ESPN omits a usable label, `round_label` remains NULL and the fixture stays in the ordinary competition group.
- The metadata update does not trigger prediction recalculation, probability snapshots, ELO updates or post-match learning. Existing fixture rows gain labels as their corresponding ESPN fixtures are seen by the normal scheduler.
- Database migration: `supabase/migrations/20261215180000_competition_round_labels.sql`.
