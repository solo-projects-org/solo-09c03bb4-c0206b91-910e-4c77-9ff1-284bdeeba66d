# 离策评估台（Off-Policy Evaluation）

用旧日志评估新策略的 Web 应用：发布策略权重与正温度、创建锁定版号的复审会话、
按批号合入 / 撤回样本，并在极端低温、极端旧对数概率下稳定给出自归一回报估值、
最大占比与加权无放回复审序。

* **零第三方运行时依赖**：仅用 Python 3.11 标准库（`http.server`）与原生 HTML/CSS/JS。
* **数值稳定**：全部权重计算在对数域以 log-sum-exp 完成，朴素 `exp` 的上溢 / 下溢
  不会影响结果；超出 float 范围的 ±∞ 权重有明确的极限语义。
* **原子拒收**：批次先全量校验、后一次性提交；任何条目非法或批号 / 样本号重号，
  整批拒收，在库原态保留。
* **零漂移复审序**：Efraimidis–Spirakis 加权无放回抽样，比较键只依赖样本自身与种子，
  撤回未入选批次不改变已抽次序，撤回后重新合入结果完全复原。
* **读不阻塞写**：样本库以不可变快照发布，评估在锁外计算；写操作从不等在途评估，
  并发读写都只见完整已提交快照，评估结束即释放随快照失效的缓存内存。
* **大规模可用**：特征以紧凑 `array('d')` 存储，点积 / 随机数 / 全库占比按版号与种子
  缓存于样本与快照，预热后单次评估为亚毫秒级，小批增撤后首轮评估约十几毫秒；
  明细支持 `limit` 只取占比降序前 N 条，大批次样本号在页面折叠显示。

---

## 一、快速开始

### Docker Compose（推荐）

```bash
docker compose up --build
# 浏览器打开 http://localhost:8000
```

### 本地直接运行（无需安装任何依赖）

```bash
python3 -m app.server          # 默认 0.0.0.0:8000
PORT=9000 python3 -m app.server
```

### 运行测试

```bash
python3 -m unittest discover -s tests -v
```

页面上可一键填入两组内置样例：

* **题面极端样例**：`w=[1]`、`T=0.001`、特征 `[-1]`，旧对数概率 `200/200/201`，
  回报 `1/2/5` → 估值 **2.043768**、最大占比 **0.422319**。
* **溢出压力样例**：`T=1e-9`、特征 `1e300`、旧对数概率 `±1e308`，
  朴素实现必然上下溢，本应用仍输出有限结果。

---

## 二、领域模型与规则

### 1. 版号（不可变，单调推进）

`POST /api/versions` 发布权重向量 `w` 与严格正温度 `T`，版号按 `v1, v2, …` 推进。
版号一经发布不可修改。

### 2. 会话（锁定版号 / 抽样额 / 种子）

`POST /api/sessions` 创建会话，锁定：

* `version_id`：之后发布新版号**不影响**任何旧会话；
* `sample_quota`：正整数抽样额；
* `seed`：整数随机种子，决定复审序的派生随机数。

### 3. 批次合入与撤回

* `POST /api/batches`：按批号合入，每条样本含
  `sample_id`（样本号）、`features`（特征）、`old_log_prob`（旧对数概率）、`reward`（回报）。
* `DELETE /api/batches/{batch_id}`：撤回整批，释放其样本号，样本号可被再次使用。
* 批号全局唯一；样本号在库内全局唯一。
* 拒收条件（HTTP 400/409，**原态保留**）：
  缺字段 / 类型错误 / NaN 与 Infinity / 特征维度与在库不一致 /
  批内样本重号 / 在库样本重号 / 批号重号。校验先于任何写入，保证原子性。

### 4. 离策权重与评估量

对样本 `i`：

```
log_w_i = <w, x_i> / T − old_log_prob_i      （权重正比于 exp(log_w_i)）
p_i     = exp(log_w_i) / Σ_j exp(log_w_j)    （自归一占比，对数域 log-sum-exp）
估值    = Σ_i p_i · reward_i
最大占比 = max_i p_i
```

空库时估值、最大占比、复审序、明细表全部置空。

### 5. 复审序（按占比加权、逐轮无放回）

采用 Efraimidis–Spirakis 加权抽样：每个样本由 `(seed, sample_id)` 确定性派生
均匀随机数 `u_i ∈ (0,1)`，键为 `key_i = u_i^(1/w_i)`，按键降序取前 `quota` 个。
实际比较的等价量为：

```
b_i = ln(−ln u_i) − log_w_i
```

`b_i` 只依赖样本自身，与在库其它样本无关，因此：

* 增 / 撤其它批次时，留存样本的相对次序**逐位不变**；
* 所有 `log_w_i` 同加常数（旧对数概率整体平移）时次序**严格不变**；
* 全程对数域比较，不存在朴素指数运算。

### 6. ±∞ 权重的极限语义（超出 float 表示范围时）

* 存在 `log_w = +∞`：这些样本平分占比（合计 1），复审序排在最前、组内均匀随机；
* 全部 `log_w = −∞`（权重全为零）：退化为均匀占比，估值取回报均值；
* 单个 `log_w = −∞`：占比为 0，复审序垫后。
* 非有限 `log_weight` 在 JSON 中以字符串 `"Infinity" / "-Infinity"` 下发
  （JSON 标准不支持 Infinity 字面量）。

---

## 三、关键性质（均由测试覆盖）

| 性质 | 对应测试 |
| --- | --- |
| 题面数值：估值 2.043768、最大占比 0.422319（误差 ≤ 1e-5） | `NumericExampleTests.test_spec_numbers` |
| `w,T` 同乘 1000：复审序不变，估值 / 占比差 ≤ 1e-12 | `InvarianceTests.test_weights_and_temperature_scaled_by_1000` |
| 旧对数概率同加 / 同减 1000：复审序不变，差值 ≤ 1e-12 | `test_old_log_prob_plus_1000` / `minus_1000` |
| `1e300 / 1e-9 / ±1e308` 溢出压力下结果仍有限、占比和为 1 | `test_extreme_overflow_pressure` |
| 拆批、打乱提交顺序，结果与单批完全一致 | `test_split_batch_reorder_gives_identical_result` |
| 撤回后重新合入：零漂移完全复原 | `test_withdraw_then_reingest_zero_drift_restoration` |
| 撤回未入选批次：已抽复审序不变 | `test_withdraw_unselected_batch_keeps_drawn_order` |
| 增撤 1 条小批的开销不随在库总数（2 万条）增长 | `test_small_batch_cost_independent_of_library_size` |
| `limit` 只裁剪明细前缀，估值 / 最大占比 / 复审序不变 | `LimitTests`、`SpecScenarioTests` |
| 3.2 万条 × 128 维、4 版号：limit=50 时估值 4.509393、首轮 66 | `SpecScenarioTests` |
| 写操作不等在途评估；并发读到的批大小总是已提交值 | `ConcurrencyTests` |
| 在途撤回不报错，评估结束后样本内存可回收 | `test_inflight_withdrawal_does_not_error_and_frees_memory` |
| 增量继承的全库分析与从零重算一致（≤1e-9） | `IncrementalCacheTests` |
| 各类非法输入整批拒收、快照前后一致 | `RejectionTests` |
| 发布新版号不改旧会话 | `VersionAndSessionTests.test_new_version_does_not_change_old_session` |
| 空库置空、重新填充后恢复 | `EmptyLibraryTests` |
| 极端权重 DTO 仍为严格 JSON（`allow_nan=False`） | `test_evaluation_dto_is_strict_json_serializable` |

---

## 四、HTTP API 速览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 评估页面 |
| GET | `/api/health` | 健康检查 |
| GET | `/api/state` | 版号 / 会话 / 批次全量快照 |
| POST | `/api/reset` | 清空全部内存状态 |
| POST | `/api/versions` | 发布版号 `{weights: number[], temperature: number>0}` |
| GET | `/api/versions` | 版号列表 |
| POST | `/api/sessions` | 建会话 `{version_id, sample_quota: 正整数, seed: 整数}` |
| GET | `/api/sessions` | 会话列表 |
| POST | `/api/batches` | 合入 `{batch_id, samples: [{sample_id, features, old_log_prob, reward}]}` |
| GET | `/api/batches` | 批次列表 |
| DELETE | `/api/batches/{batch_id}` | 撤回批次、释放样本号 |
| GET | `/api/sessions/{id}/evaluation` | 评估结果（估值 / 最大占比 / 复审序 / 明细） |
| GET | `/api/sessions/{id}/evaluation?limit=N` | 同上，`samples` 只返回占比降序前 N 条（N 为非负整数；缺省全量；非法 400） |

错误响应统一为 `{"error": "...", "message": "..."}`，状态码：
400 数据错误、404 资源不存在、409 冲突拒收。

### `limit` 语义（可选）

* 缺省（不传）时返回全量明细，`limit` 字段为 `null`。
* 传值时 `samples` 只返回**占比降序的前 `limit` 条**，且与全量结果的前缀逐条相同。
* 估值、最大占比、复审序**始终按全库计算**，`limit` 不改变它们。
* `limit` 必须是非负整数；空串、负数、小数、非数字、重复参数均返回 400。
* 页面默认 `limit=50`，可自行调整；大批次样本号在列表中折叠显示。

---

## 五、目录结构

```
.
├── app/
│   ├── __init__.py
│   ├── core.py            # 领域引擎：版号/会话/批次/对数域评估/复审序
│   ├── server.py          # 标准库 HTTP 服务与路由
│   └── static/
│       ├── index.html     # 评估页
│       ├── styles.css
│       └── app.js         # 前端交互与不变量自检
├── tests/
│   └── test_core.py       # 42 个 unittest 用例
├── Dockerfile
├── docker-compose.yml
├── requirements.txt       # 无第三方依赖（保留以便扩展）
└── README.md
```

## 六、设计备注

* 存储为不可变快照：写操作在写锁内一次性换入新快照（成员表原地维护、
  条目表仅复制指针），读者只取快照引用后在锁外计算。因此合入 / 撤回从不等待评估，
  评估也不会读到半提交状态；评估局部引用释放后，被撤回批次的内存自然回收。
  对旧快照的惰性缓存填充与写操作互不阻塞（填充只写条目自身与旧快照的分析表）。
* 特征用 `array('d')`（每维 8 字节）紧凑存放；每条样本缓存“版号 → 点积 / 对数权重”
  与“种子 → 随机数 / 复审序键”，每个快照缓存“版号 → 全库分析（平移 exp 权重、
  估值、最大占比、明细序）”与“(版号, 种子, 抽样额) → 复审序”。小批合入 / 撤回时
  分析结果按 `exps` 增量迁移、复审序键只补算新样本：预热后单次评估为亚毫秒级，
  小改动后的首轮评估约十几毫秒（仅指针级迁移，不重做全库点积）。
* 随机数由 SHA-256(种子, 样本号) 派生，同种子同样本号永远同结果，
  不依赖全局 RNG 状态，因此撤回 / 重洗不会污染复审序。
* 服务端 JSON 解析拒绝 `NaN / Infinity` 字面量，输出同样为严格 JSON。
