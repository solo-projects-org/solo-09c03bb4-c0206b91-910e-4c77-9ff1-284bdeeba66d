"""离策评估核心引擎（零第三方依赖）。

设计要点
========

1. 版号（Version）
   发布不可变的权重向量 ``w`` 与严格正温度 ``T``，版号单调推进。
   会话创建时锁定版号，之后发布新版号不影响旧会话。

2. 会话（Session）
   锁定版号、正整数抽样额 ``quota`` 与整数种子 ``seed``。

3. 批次（Batch）/ 样本（Sample）
   按批号合入，批号唯一；样本号在库内全局唯一。撤回按批号释放其样本号。
   合入采用“先全量校验、后一次性提交”，任一条目不合法即整体拒收、原态保留。

4. 离策权重（自归一重要性采样）
   ``log_w_i = <w, x_i> / T - old_log_prob_i``
   全流程在对数域用 log-sum-exp 完成，极端低温 / 极端旧对数概率下
   朴素 ``exp`` 的上溢、下溢都不会影响结果。

5. 复审序
   采用 Efraimidis–Spirakis 加权无放回抽样，键为
   ``key_i = u_i^(1/w_i)``（``u_i`` 由种子与样本号确定性派生，
   ``w_i = exp(log_w_i)`` 为未归一化权重）。实际比较使用与在库其它样本
   完全无关的量 ``b_i = ln(-ln u_i) - log_w_i`` 降序排列，因此撤回其它
   批次时留存样本的相对次序逐位不变，且旧对数概率整体加减常数时次序严格不变。

6. 快照、缓存与并发（性能改造的核心）

   * **不可变快照**：样本库以 ``_Snapshot`` 发布。写操作（合入 / 撤回）在写锁内
     复制顶层容器、一次性换入新快照，读者拿到的永远是某个完整已提交时刻。
   * **评估在锁外**：``evaluate`` 只在锁内取会话、版号与快照引用，随后全部
     计算与排序在锁外完成。写操作从不等在途评估；并发读写都只见已提交快照；
     在途评估结束后局部引用释放，被撤回批次的内存即可回收。
   * **紧凑特征存储**：特征以 ``array('d')``（每维 8 字节）保存，避免数万条
     128 维样本产生数百兆 Python float 对象。
   * **派生缓存**：每条样本缓存“按版号算好的点积 / 对数权重”与
     “按种子派生的 ``u`` 及复审序键”；每个快照缓存“每版号的全库分析
     （平移后的 exp 权重 / 估值 / 最大占比 / 明细序）”与
     “每 (版号, 种子, 抽样额) 的复审序”。小批合入 / 撤回时，全库分析按
     ``exps`` 增量迁移到新快照（不重扫点积），复审序键也只补算新样本。
     预热后单次评估为亚毫秒级；小改动后的首轮评估约十几毫秒。
   * **明细限流**：``evaluate(..., limit=k)`` 只构造占比降序的前 ``k`` 条明细；
     全库估值、最大占比、复审序仍按全库计算，结果与不设 limit 完全一致。
"""

from __future__ import annotations

import hashlib
import heapq
import math
import operator
import threading
from array import array
from dataclasses import dataclass, field
from typing import Any

_MUL = operator.mul
_FSUM = math.fsum
_EXP = math.exp
_LOG = math.log
_INF = math.inf


class ValidationError(ValueError):
    """请求数据不合法（映射 HTTP 400）。"""


class NotFoundError(LookupError):
    """目标资源不存在（映射 HTTP 404）。"""


class ConflictError(ValueError):
    """与在库状态冲突，拒收并保留原态（映射 HTTP 409）。"""


# --------------------------------------------------------------------------- #
# 校验工具
# --------------------------------------------------------------------------- #

def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} 必须是数值")
    result = float(value)
    if not math.isfinite(result):
        raise ValidationError(f"{name} 必须是有限数值（不接受 NaN/Infinity）")
    return result


def _positive_number(value: Any, name: str) -> float:
    result = _finite_number(value, name)
    if result <= 0.0:
        raise ValidationError(f"{name} 必须严格为正")
    return result


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} 必须是正整数")
    if value <= 0:
        raise ValidationError(f"{name} 必须是正整数")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} 必须是非负整数")
    if value < 0:
        raise ValidationError(f"{name} 必须是非负整数")
    return value


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} 必须是整数")
    return value


def _sample_id(value: Any) -> str | int:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValidationError("样本号必须是字符串或整数")
    if isinstance(value, str) and not value:
        raise ValidationError("样本号不能为空字符串")
    return value


def _batch_id(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValidationError("批号必须是非空字符串")
    return value


def _log_sum_exp(values: list[float]) -> float:
    """数值稳定的 log-sum-exp；输入均为有限值。"""
    biggest = max(values)
    # 差距过大时远端项下溢为 0.0，至少最大项贡献 1.0，log 始终有定义。
    return biggest + _LOG(_FSUM(_EXP(v - biggest) for v in values))


def _unit_uniform(seed: int, sample_id: str | int) -> float:
    """由 (种子, 样本号) 确定性派生 (0,1) 上的伪随机数。"""
    digest = hashlib.sha256(
        f"{seed}\u0000{sample_id}".encode("utf-8")
    ).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64
    # 理论上可为 0，给一个极小正值保证 log 有定义。
    return u if u > 0.0 else 2.0**-64


def _infinity_label(value: float) -> str:
    """把 ±inf 转成 JSON 可表达的字符串标签。"""
    if value > 0:
        return "Infinity"
    if value < 0:
        return "-Infinity"
    return "NaN"


def _log_weight_dto(value: float) -> float | str:
    """明细里的对数权重；非有限值以字符串标签下发（严格 JSON）。"""
    return value if math.isfinite(value) else _infinity_label(value)


# --------------------------------------------------------------------------- #
# 数据模型
# --------------------------------------------------------------------------- #

@dataclass(frozen=True, slots=True)
class Version:
    version_id: str
    weights: tuple[float, ...]
    temperature: float
    created_at: float


@dataclass(frozen=True, slots=True)
class Session:
    session_id: str
    version_id: str
    sample_quota: int
    seed: int
    created_at: float


@dataclass(frozen=True, slots=True)
class Sample:
    sample_id: str | int
    features: Any  # array('d')：紧凑双精度存储
    old_log_prob: float
    reward: float


@dataclass(slots=True)
class _Entry:
    """已提交快照中的一条样本及其只读派生缓存。

    缓存只依赖不可变的样本自身（样本号 / 特征 / 旧对数概率）、版号与种子，
    因此可随条目跨快照复用（合入 / 撤回只搬运条目对象）。
    **写入这些缓存的只有评估读路径**（在锁外进行），因此填充永不阻塞写操作；
    多个评估线程并发填充时写入同值（GIL 下 dict 单次 get / set 原子），
    无需额外加锁；条目离开快照后其缓存随条目一起回收。
    """

    sample: Sample
    sid_text: str
    dots: dict[str, float] = field(default_factory=dict)
    log_weights: dict[str, float] = field(default_factory=dict)
    uniforms: dict[int, tuple[float, float]] = field(default_factory=dict)
    rank_targets: dict[tuple[str, int], float] = field(default_factory=dict)
    # 条目级“未命中锁”：只保护本条目缓存，与 Store 写锁完全无关。
    # 并发评估对同一批条目只做一次 O(维数) 点积与 SHA-256，其余线程直接复用。
    _fill_lock: threading.Lock = field(default_factory=threading.Lock)

    def log_weight(self, version: Version) -> float:
        cached = self.log_weights.get(version.version_id)
        if cached is not None:
            return cached
        with self._fill_lock:
            cached = self.log_weights.get(version.version_id)
            if cached is not None:
                return cached
            dot = self.dots.get(version.version_id)
            if dot is None:
                dot = _FSUM(map(_MUL, version.weights, self.sample.features))
                self.dots[version.version_id] = dot
            cached = dot / version.temperature - self.sample.old_log_prob
            self.log_weights[version.version_id] = cached
            return cached

    def uniform(self, seed: int) -> tuple[float, float]:
        cached = self.uniforms.get(seed)
        if cached is not None:
            return cached
        with self._fill_lock:
            cached = self.uniforms.get(seed)
            if cached is not None:
                return cached
            u = _unit_uniform(seed, self.sample.sample_id)
            cached = (u, _LOG(-_LOG(u)))
            self.uniforms[seed] = cached
            return cached

    def rank_target(self, version_id: str, seed: int, lw: float) -> float:
        """复审序的升序比较键（组内），与旧实现的元组第二项逐位一致。

        Efraimidis–Spirakis 按 ``key = u^(1/w)`` 降序抽取，等价于
        ``b = ln(-ln u) - log_w`` 升序；旧实现以 ``-b`` 升序比较。
        只依赖样本自身、版号与种子，因此可安全缓存。
        """
        cache_key = (version_id, seed)
        cached = self.rank_targets.get(cache_key)
        if cached is not None:
            return cached
        if lw == _INF:
            # +inf 权重内部等价于均匀抽取：u 升序。
            target = self.uniform(seed)[0]
        elif lw == -_INF:
            # 零权重样本只能排在最后，组内按样本号确定序。
            target = 0.0
        else:
            target = lw - self.uniform(seed)[1]
        self.rank_targets[cache_key] = target
        return target


@dataclass(slots=True)
class _Analysis:
    """某版号对某快照的全库分析结果（只依赖快照与版号，可跨评估复用）。

    常规情形（对数权重全为有限值）只保存 ``shift = max(log_w)`` 与
    ``exps[i] = exp(log_w_i - shift)``：占比为 ``exps[i] / Σexps``，
    因此小幅合入 / 撤回只需复制并增删 ``exps``，无需重算全库。
    极端情形（出现 ±inf 权重）直接保存最终的占比 ``fixed_shares``。
    估值、最大占比、明细序都在首次需要时计算并按对象缓存（对象发布后
    逻辑上不可变）。
    """

    shift: float | None
    exps: list[float] | None
    fixed_shares: list[float] | None
    _metrics: tuple[float, float, float] | None = None
    _detail_order: list[int] | None = None
    _order_covers: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def fixed(self) -> bool:
        return self.fixed_shares is not None

    def keys(self) -> list[float]:
        """用于占比 / 排序的权重键：常规为 exps，极端为已归一占比。"""
        return self.fixed_shares if self.fixed else self.exps

    def metrics(self, entries: list["_Entry"]) -> tuple[float, float, float]:
        """返回 ``(total, estimate, max_share)``；首次计算后缓存。"""
        metrics = self._metrics
        if metrics is None:
            with self._lock:
                metrics = self._metrics
                if metrics is None:
                    if self.fixed:
                        shares = self.fixed_shares
                        total = 1.0
                    else:
                        exps = self.exps
                        total = _FSUM(exps)
                        shares = [p / total for p in exps]
                        # 浮点兜底：归一化后求和严格贴近 1（与全量路径一致）。
                        share_sum = _FSUM(shares)
                        if share_sum and share_sum != 1.0:
                            shares = [p / share_sum for p in shares]
                            total = 1.0 / share_sum * total
                    estimate = _FSUM(
                        map(_MUL, shares,
                            (entry.sample.reward for entry in entries))
                    )
                    max_share = max(shares)
                    metrics = (total, estimate, max_share)
                    self._metrics = metrics
        return metrics

    def detail_order(self, wanted: int | None = None) -> list[int]:
        """占比降序的样本下标（列表序）；稳定排序，与旧实现明细序一致。

        需要的前缀长度 ``wanted`` 小于全库时用 ``heapq.nsmallest``（与
        ``sorted(...)[:n]`` 等价），并把结果按 ``wanted`` 缓存；全量请求
        则做稳定排序并缓存，两者对同一前缀给出相同结果。
        """
        order = self._detail_order
        if order is not None and (wanted is None or self._order_covers >= wanted):
            return order if wanted is None else order[:wanted]
        keys = self.keys()
        count = len(keys)
        if wanted is not None and wanted < count:
            limited = heapq.nsmallest(
                wanted, range(count), key=lambda i: -keys[i]
            )
            # 若已有更长的缓存则保留更长者。
            if order is None or len(limited) > len(order):
                with self._lock:
                    self._detail_order = limited
                    self._order_covers = len(limited)
                return limited
            return order[:wanted]
        with self._lock:
            order = self._detail_order
            if order is None or self._order_covers < count:
                order = sorted(range(count), key=lambda i: -keys[i])
                self._detail_order = order
                self._order_covers = count
        return order if wanted is None else order[:wanted]


@dataclass(slots=True)
class _Snapshot:
    """某一已提交时刻的冻结视图。

    ``batches`` / ``entries`` 由写者独占、交棒后不再修改；样本号 → 条目的
    成员表只由写者在写锁内读写，故留在 ``Store`` 上原地维护，不随快照复制。
    ``analyses`` / ``ranks`` 是只读函数的惰性记忆（逐条派生量缓存在
    ``_Entry`` 内），多个评估线程并发填充时写入同值（在 GIL 下 dict 单次
    get / set 原子），因此无需额外加锁。新快照换入后旧快照连同其缓存可被
    整体回收。
    """

    batches: dict[str, tuple[str | int, ...]]
    entries: list[_Entry]
    dimension: int | None
    library_size: int
    analyses: dict[str, _Analysis] = field(default_factory=dict)
    # 复审序缓存：(版号, 种子, 抽样额) → 前 quota 个样本下标。
    ranks: dict[tuple[str, int, int], list[int]] = field(default_factory=dict)
    # 惰性记忆的计算锁：只串行化“同一快照内的重复重算”，
    # 与 Store 写锁无关，写操作照旧不会被评估阻塞。
    # 四个会话并发评估同一版号时，全库分析 / 复审序只算一遍。
    analysis_lock: threading.Lock = field(default_factory=threading.Lock)
    rank_lock: threading.Lock = field(default_factory=threading.Lock)


_EMPTY_SNAPSHOT = _Snapshot(
    batches={}, entries=[], dimension=None, library_size=0
)


# --------------------------------------------------------------------------- #
# 存储 / 引擎
# --------------------------------------------------------------------------- #

class Store:
    """线程安全的快照式内存存储。

    读路径先取不可变快照引用、随后在锁外完成全部计算；写路径在写锁内
    一次性换入新快照。因此写操作不会等待在途评估，评估也不会读到
    半提交状态。派生缓存（样本点积 / 随机数 / 复审序键、按版号的全库
    分析、复审序）在快照失效时按条目与 ``exps`` 增量迁移。
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._versions: dict[str, Version] = {}
        self._sessions: dict[str, Session] = {}
        # 样本号 → 条目：只在写锁内原地维护（读者从不访问），
        # 因此写操作不必为它复制整张映射，显著降低大库上的写延迟与 GC 压力。
        self._samples: dict[str | int, _Entry] = {}
        self._snapshot: _Snapshot = _EMPTY_SNAPSHOT
        self._version_seq = 0
        self._session_seq = 0

    # ----- 内部：快照换入 ------------------------------------------------ #

    def _commit(
        self,
        batches: dict[str, tuple[str | int, ...]],
        entries: list[_Entry],
        dimension: int | None,
        analyses: dict[str, _Analysis] | None = None,
    ) -> None:
        """以全新冻结容器原子替换当前快照（调用方持有写锁）。

        ``analyses`` 为已按新条目序增量迁移的全库分析（见
        ``_inherit_after_add`` / ``_inherit_after_remove``）：小批增撤后
        首轮评估无需重扫全库点积。
        """
        self._snapshot = _Snapshot(
            batches=batches,
            entries=entries,
            dimension=dimension,
            library_size=len(entries),
            analyses=analyses or {},
        )

    # ----- 增量继承全库分析 ---------------------------------------------- #

    def _inherit_after_add(
        self,
        snap: _Snapshot,
        new_entries: list[_Entry],
        prepared: list[Sample],
    ) -> dict[str, _Analysis]:
        """合入小批时把旧快照的分析结果迁移到新条目序。

        常规情形（全库有限）只需在 ``exps`` 尾部追加新样本的
        ``exp(log_w - shift)``；若新样本更大则整体重缩放一次。
        极端情形或尚无缓存时返回空表，交由首轮评估重算（保证结果正确）。
        """
        carried: dict[str, _Analysis] = {}
        old_count = len(snap.entries)
        # 评估线程可能正往旧快照的 analyses 里惰性填结果，这里遍历副本避让。
        for version_id, analysis in list(snap.analyses.items()):
            if analysis.fixed or analysis.exps is None:
                continue
            version = self._versions.get(version_id)
            if version is None:
                continue
            shift = analysis.shift
            tail = []
            new_shift = shift
            for sample in prepared:
                entry = new_entries[old_count + len(tail)]
                lw = entry.log_weight(version)
                if not math.isfinite(lw):
                    tail = None
                    break
                if lw > new_shift:
                    new_shift = lw
                tail.append(lw)
            if tail is None:
                continue
            if new_shift != shift:
                ratio = _EXP(shift - new_shift)
                exps = [p * ratio for p in analysis.exps]
                shift = new_shift
            else:
                exps = list(analysis.exps)
            exps.extend(_EXP(lw - shift) for lw in tail)
            carried[version_id] = _Analysis(shift=shift, exps=exps,
                                            fixed_shares=None)
        return carried

    def _inherit_after_remove(
        self,
        snap: _Snapshot,
        new_entries: list[_Entry],
        released: set[str | int],
    ) -> dict[str, _Analysis]:
        """撤回批时把旧快照的分析结果迁移到剩余条目序。"""
        carried: dict[str, _Analysis] = {}
        kept = [i for i, entry in enumerate(snap.entries)
                if entry.sample.sample_id not in released]
        for version_id, analysis in list(snap.analyses.items()):
            if analysis.fixed or analysis.exps is None:
                continue
            exps = analysis.exps
            carried[version_id] = _Analysis(
                shift=analysis.shift,
                exps=[exps[i] for i in kept],
                fixed_shares=None,
            )
        return carried

    # ----- 版号 ----------------------------------------------------------- #

    def publish_version(self, weights: Any, temperature: Any) -> dict:
        if not isinstance(weights, list) or not weights:
            raise ValidationError("权重向量必须是非空数组")
        parsed = tuple(_finite_number(w, f"权重[{i}]") for i, w in enumerate(weights))
        temp = _positive_number(temperature, "温度")

        with self._lock:
            dimension = self._snapshot.dimension
            if dimension is not None and len(parsed) != dimension:
                raise ValidationError(
                    f"权重维度 {len(parsed)} 与在库维度 {dimension} 不一致"
                )
            self._version_seq += 1
            version_id = f"v{self._version_seq}"
            version = Version(
                version_id=version_id,
                weights=parsed,
                temperature=temp,
                created_at=_now(),
            )
            self._versions[version_id] = version
            if dimension is None:
                # 首个版号锁定特征维度（与历史行为一致）：此后入批需匹配。
                snap = self._snapshot
                self._commit(snap.batches, snap.entries, len(parsed))
            return self._version_dto(version)

    def list_versions(self) -> list[dict]:
        with self._lock:
            return [self._version_dto(v) for v in self._versions.values()]

    # ----- 会话 ----------------------------------------------------------- #

    def create_session(self, version_id: Any, sample_quota: Any, seed: Any) -> dict:
        if not isinstance(version_id, str) or not version_id:
            raise ValidationError("version_id 必须是非空字符串")
        quota = _positive_int(sample_quota, "抽样额")
        seed_value = _integer(seed, "种子")

        with self._lock:
            if version_id not in self._versions:
                raise NotFoundError(f"版号 {version_id} 不存在")
            self._session_seq += 1
            session_id = f"s{self._session_seq}"
            session = Session(
                session_id=session_id,
                version_id=version_id,
                sample_quota=quota,
                seed=seed_value,
                created_at=_now(),
            )
            self._sessions[session_id] = session
            return self._session_dto(session)

    def list_sessions(self) -> list[dict]:
        with self._lock:
            return [self._session_dto(s) for s in self._sessions.values()]

    # ----- 批次合入 / 撤回 ------------------------------------------------ #

    def ingest_batch(self, batch_id: Any, samples: Any) -> dict:
        bid = _batch_id(batch_id)
        if not isinstance(samples, list) or not samples:
            raise ValidationError("samples 必须是非空数组")

        with self._lock:
            snap = self._snapshot
            if bid in snap.batches:
                raise ConflictError(f"批号 {bid} 已存在，拒收以保留原态")

            prepared: list[Sample] = []
            seen_in_batch: set[str | int] = set()
            dimension = snap.dimension

            # 先全量校验，任何异常都不触碰在库状态。
            for index, item in enumerate(samples):
                if not isinstance(item, dict):
                    raise ValidationError(f"样本[{index}] 必须是对象")

                sid = _sample_id(item.get("sample_id"))
                if sid in seen_in_batch:
                    raise ValidationError(f"批内样本号 {sid} 重号，整批拒收")
                if sid in self._samples:
                    raise ConflictError(
                        f"样本号 {sid} 已在库（在库样本重号），整批拒收"
                    )

                raw_features = item.get("features")
                if not isinstance(raw_features, list) or not raw_features:
                    raise ValidationError(f"样本 {sid} 的 features 必须是非空数组")
                features = array(
                    "d",
                    (
                        _finite_number(x, f"样本 {sid} 特征[{i}]")
                        for i, x in enumerate(raw_features)
                    ),
                )
                if dimension is None:
                    dimension = len(features)
                elif len(features) != dimension:
                    raise ValidationError(
                        f"样本 {sid} 特征维度 {len(features)} 与在库维度 {dimension} 不一致"
                    )

                old_log_prob = _finite_number(
                    item.get("old_log_prob"), f"样本 {sid} old_log_prob"
                )
                reward = _finite_number(item.get("reward"), f"样本 {sid} reward")

                seen_in_batch.add(sid)
                prepared.append(
                    Sample(
                        sample_id=sid,
                        features=features,
                        old_log_prob=old_log_prob,
                        reward=reward,
                    )
                )

            # 校验通过：一次性换入新快照。成员表原地追加、条目表复制指针，
            # 二者都在写锁内完成，读者只会看到提交后的完整视图。
            new_entries = list(snap.entries)
            for sample in prepared:
                entry = _Entry(sample=sample, sid_text=str(sample.sample_id))
                self._samples[sample.sample_id] = entry
                new_entries.append(entry)
            new_batches = dict(snap.batches)
            new_batches[bid] = tuple(s.sample_id for s in prepared)
            analyses = self._inherit_after_add(
                snap, new_entries, prepared
            )
            self._commit(new_batches, new_entries, dimension, analyses)

            return {
                "batch_id": bid,
                "ingested": len(prepared),
                "library_size": len(new_entries),
            }

    def withdraw_batch(self, batch_id: Any) -> dict:
        bid = _batch_id(batch_id)
        with self._lock:
            snap = self._snapshot
            entry_ids = snap.batches.get(bid)
            if entry_ids is None:
                raise NotFoundError(f"批号 {bid} 不存在，状态未改变")
            released = set(entry_ids)
            for sid in entry_ids:
                # 批号唯一且样本号全局唯一，删除的必然是本批样本。
                self._samples.pop(sid, None)
            new_entries = [
                entry
                for entry in snap.entries
                if entry.sample.sample_id not in released
            ]
            new_batches = dict(snap.batches)
            del new_batches[bid]
            analyses = self._inherit_after_remove(
                snap, new_entries, released
            )
            self._commit(new_batches, new_entries, snap.dimension, analyses)
            return {
                "batch_id": bid,
                "released": len(entry_ids),
                "library_size": len(new_entries),
            }

    def list_batches(self) -> list[dict]:
        with self._lock:
            snap = self._snapshot
            return [
                {
                    "batch_id": bid,
                    "sample_count": len(ids),
                    "sample_ids": list(ids),
                }
                for bid, ids in snap.batches.items()
            ]

    # ----- 评估 ----------------------------------------------------------- #

    def evaluate(self, session_id: Any, limit: Any = None) -> dict:
        """评估会话。

        ``limit`` 为可选非负整数：给出时 ``samples`` 明细只返回占比降序的前
        ``limit`` 条；估值、最大占比与复审序始终基于全库计算，与不设 limit
        的结果逐位一致。``limit=0`` 返回空明细。非法 limit 抛 ``ValidationError``。
        """
        if not isinstance(session_id, str) or not session_id:
            raise ValidationError("session_id 必须是非空字符串")
        if limit is not None:
            limit = _non_negative_int(limit, "limit")

        # 只在锁内取不可变引用，计算全部在锁外：写操作永不等在途评估。
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise NotFoundError(f"会话 {session_id} 不存在")
            version = self._versions[session.version_id]
            snap = self._snapshot

        return self._evaluate(session, version, snap, limit)

    def _evaluate(
        self,
        session: Session,
        version: Version,
        snap: _Snapshot,
        limit: int | None,
    ) -> dict:
        result: dict[str, Any] = {
            "session_id": session.session_id,
            "version_id": version.version_id,
            "weights": list(version.weights),
            "temperature": version.temperature,
            "sample_quota": session.sample_quota,
            "seed": session.seed,
            "library_size": snap.library_size,
            "empty": snap.library_size == 0,
            "limit": limit,
            "estimate": None,
            "max_share": None,
            "rounds": [],
            "samples": [],
        }
        if not snap.entries:
            # 空库置空。
            return result

        analysis = self._analysis(snap, version)
        picked = self._ranked(snap, version, analysis, session.seed,
                              session.sample_quota)

        entries = snap.entries
        total, estimate, max_share = analysis.metrics(entries)
        keys = analysis.keys()  # exps 或已归一占比

        # 复审序各轮的全局占比：p_i = keys[i] / total。
        remaining_sum = total
        rounds: list[dict[str, Any]] = []
        for round_no, idx in enumerate(picked, start=1):
            sample = entries[idx].sample
            share = keys[idx] / total
            conditional = share / remaining_sum if remaining_sum > 0 else None
            rounds.append(
                {
                    "round": round_no,
                    "sample_id": sample.sample_id,
                    "share": share,
                    "conditional_share": conditional,
                    "reward": sample.reward,
                }
            )
            remaining_sum -= share

        # 明细按占比降序，最多构造前 limit 条（None = 全量）。
        # 全量路径即“占比降序稳定排序”，限流路径取其前缀，明细序完全一致。
        count = len(entries)
        wanted = count if limit is None else min(limit, count)
        detail_idx = analysis.detail_order(wanted)

        per_sample = [
            {
                "sample_id": entries[i].sample.sample_id,
                "features": list(entries[i].sample.features),
                "old_log_prob": entries[i].sample.old_log_prob,
                "reward": entries[i].sample.reward,
                # JSON 不支持 ±Infinity 字面量：非有限对数权重以字符串下发。
                "log_weight": _log_weight_dto(entries[i].log_weight(version)),
                "share": keys[i] / total,
            }
            for i in detail_idx
        ]

        result.update(
            estimate=estimate,
            max_share=max_share,
            rounds=rounds,
            samples=per_sample,
        )
        return result

    # ----- 全库分析（按版号缓存于快照） ---------------------------------- #

    @staticmethod
    def _analysis(snap: _Snapshot, version: Version) -> _Analysis:
        cached = snap.analyses.get(version.version_id)
        if cached is not None:
            return cached
        with snap.analysis_lock:
            cached = snap.analyses.get(version.version_id)
            if cached is not None:
                return cached
            return Store._analysis_locked(snap, version)

    @staticmethod
    def _analysis_locked(snap: _Snapshot, version: Version) -> _Analysis:
        entries = snap.entries
        count = len(entries)
        version_id = version.version_id

        # 对数域权重；点积与对数权重按 (样本, 版号) 缓存在条目内，预热后无需重算。
        log_weights = [entry.log_weight(version) for entry in entries]

        # 常见情形（无 ±inf）：保存平移后的 exp 权重，占比按需归一。
        if all(map(math.isfinite, log_weights)):
            shift = max(log_weights)
            exps = [_EXP(lw - shift) for lw in log_weights]
            analysis = _Analysis(shift=shift, exps=exps, fixed_shares=None)
        else:
            analysis = _Analysis(
                shift=None, exps=None,
                fixed_shares=Store._extreme_shares(log_weights),
            )
        snap.analyses[version_id] = analysis
        return analysis

    @staticmethod
    def _extreme_shares(log_weights: list[float]) -> list[float]:
        """±inf 权重下的极限占比（合计严格贴近 1）。"""
        count = len(log_weights)
        positive_inf_idx = [
            i for i, lw in enumerate(log_weights) if lw == _INF
        ]
        if positive_inf_idx:
            shares = [0.0] * count
            each = 1.0 / len(positive_inf_idx)
            for i in positive_inf_idx:
                shares[i] = each
            return shares
        if all(lw == -_INF for lw in log_weights):
            # 全部权重为零：退化为均匀占比，估值取回报均值。
            return [1.0 / count] * count
        log_total = _log_sum_exp(
            [lw for lw in log_weights if lw != _INF and lw != -_INF]
        )
        shares = [
            0.0 if lw == -_INF else _EXP(lw - log_total) for lw in log_weights
        ]
        # 浮点兜底：归一化后求和严格贴近 1。
        share_sum = _FSUM(shares)
        if share_sum and share_sum != 1.0:
            shares = [p / share_sum for p in shares]
        return shares

    # ----- 复审序（按版号 / 种子 / 抽样额缓存于快照） -------------------- #

    @staticmethod
    def _ranked(
        snap: _Snapshot,
        version: Version,
        analysis: _Analysis,
        seed: int,
        quota: int,
    ) -> list[int]:
        key = (version.version_id, seed, quota)
        cached = snap.ranks.get(key)
        if cached is not None:
            return cached
        with snap.rank_lock:
            cached = snap.ranks.get(key)
            if cached is not None:
                return cached
            return Store._ranked_locked(snap, version, analysis, seed, quota, key)

    @staticmethod
    def _ranked_locked(
        snap: _Snapshot,
        version: Version,
        analysis: _Analysis,
        seed: int,
        quota: int,
        key: tuple[str, int, int],
    ) -> list[int]:
        entries = snap.entries
        version_id = version.version_id

        # 复议序键：命中条目缓存就直接取用；只有新入批的少量样本需要重算，
        # 因此小批合入不会牵动全库。
        cache_key = (version_id, seed)
        targets = [0.0] * len(entries)
        missing: list[int] = []
        for index, entry in enumerate(entries):
            target = entry.rank_targets.get(cache_key)
            if target is None:
                missing.append(index)
            else:
                targets[index] = target
        for index in missing:
            entry = entries[index]
            targets[index] = entry.rank_target(
                version_id, seed, entry.log_weight(version)
            )

        # Efraimidis–Spirakis：按 (组, 组内键, 样本号文本, 下标) 升序取前 quota 个。
        # 键只依赖样本自身与种子 → 增撤其它批次不改留存样本相对次序。
        # 常规全局有限时组恒为 1，先用 nsmallest 按下标取候选阈值，
        # 再按 (样本号文本, 下标) 处理并列，语义与整元组排序逐位一致。
        picked = Store._select_ranked(entries, version, analysis, targets, quota)
        indices = [item[3] for item in picked]
        snap.ranks[key] = indices
        return indices

    @staticmethod
    def _select_ranked(
        entries: list[_Entry],
        version: Version,
        analysis: _Analysis,
        targets: list[float],
        quota: int,
    ) -> list[tuple[int, float, str, int]]:
        """复审序取前 quota 个，结果与 ``sorted(元组)[:quota]`` 完全一致。

        常规有限权重：全部同组，先用 nsmallest 找到第 quota 小的键，
        再只用候选者做小规模精确排序——把每轮评估的元组构造从全库
        规模降到 quota 级别。极端 ±inf 权重回落到全量构造。
        """
        count = len(entries)
        if analysis.fixed:
            # 极端 ±inf 权重：分组必须依据对数权重本身（占比可能下溢为 0）。
            ranked = []
            for index, entry in enumerate(entries):
                lw = entry.log_weight(version)
                group = 0 if lw == _INF else 2 if lw == -_INF else 1
                ranked.append(
                    (group, targets[index], entry.sid_text, index)
                )
            return heapq.nsmallest(quota, ranked)
        if quota >= count:
            return sorted(
                (1, targets[i], entries[i].sid_text, i) for i in range(count)
            )
        threshold = heapq.nsmallest(quota, targets)[-1]
        candidates = [
            (targets[i], entries[i].sid_text, i)
            for i in range(count)
            if targets[i] <= threshold
        ]
        candidates.sort()
        # 截断到 quota 条：若候选刚好超过 quota，取最小的 quota 条；
        # 由于阈值是第 quota 小的键，候选里必然至少覆盖前 quota。
        return [(1, key, sid, index) for key, sid, index in candidates[:quota]]

    # ----- 调试 / 演示 ---------------------------------------------------- #

    def reset(self) -> dict:
        with self._lock:
            self._versions.clear()
            self._sessions.clear()
            self._samples.clear()
            self._snapshot = _EMPTY_SNAPSHOT
            self._version_seq = 0
            self._session_seq = 0
            return {"status": "ok"}

    def snapshot(self) -> dict:
        with self._lock:
            versions = [self._version_dto(v) for v in self._versions.values()]
            sessions = [self._session_dto(s) for s in self._sessions.values()]
            snap = self._snapshot
            batches = [
                {
                    "batch_id": bid,
                    "sample_count": len(ids),
                    "sample_ids": list(ids),
                }
                for bid, ids in snap.batches.items()
            ]
            return {
                "dimension": snap.dimension,
                "library_size": snap.library_size,
                "versions": versions,
                "sessions": sessions,
                "batches": batches,
            }

    # ----- DTO ------------------------------------------------------------ #

    @staticmethod
    def _version_dto(version: Version) -> dict:
        return {
            "version_id": version.version_id,
            "weights": list(version.weights),
            "temperature": version.temperature,
            "created_at": version.created_at,
        }

    @staticmethod
    def _session_dto(session: Session) -> dict:
        return {
            "session_id": session.session_id,
            "version_id": session.version_id,
            "sample_quota": session.sample_quota,
            "seed": session.seed,
            "created_at": session.created_at,
        }


def _now() -> float:
    import time

    return time.time()
