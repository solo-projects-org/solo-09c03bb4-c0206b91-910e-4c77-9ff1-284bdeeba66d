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
"""

from __future__ import annotations

import hashlib
import math
import threading
from dataclasses import dataclass, field
from typing import Any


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
    return biggest + math.log(math.fsum(math.exp(v - biggest) for v in values))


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


# --------------------------------------------------------------------------- #
# 数据模型
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Version:
    version_id: str
    weights: tuple[float, ...]
    temperature: float
    created_at: float


@dataclass(frozen=True)
class Session:
    session_id: str
    version_id: str
    sample_quota: int
    seed: int
    created_at: float


@dataclass(frozen=True)
class Sample:
    sample_id: str | int
    features: tuple[float, ...]
    old_log_prob: float
    reward: float


@dataclass
class _Batch:
    batch_id: str
    sample_ids: list[str | int] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# 存储 / 引擎
# --------------------------------------------------------------------------- #

class Store:
    """线程安全的内存存储；所有公开方法都在同一把锁内原子完成。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._versions: dict[str, Version] = {}
        self._sessions: dict[str, Session] = {}
        self._batches: dict[str, _Batch] = {}
        self._samples: dict[str | int, Sample] = {}
        self._dimension: int | None = None
        self._version_seq = 0
        self._session_seq = 0

    # ----- 版号 ----------------------------------------------------------- #

    def publish_version(self, weights: Any, temperature: Any) -> dict:
        if not isinstance(weights, list) or not weights:
            raise ValidationError("权重向量必须是非空数组")
        parsed = tuple(_finite_number(w, f"权重[{i}]") for i, w in enumerate(weights))
        temp = _positive_number(temperature, "温度")

        with self._lock:
            if self._dimension is not None and len(parsed) != self._dimension:
                raise ValidationError(
                    f"权重维度 {len(parsed)} 与在库维度 {self._dimension} 不一致"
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
            if self._dimension is None:
                self._dimension = len(parsed)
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
            if bid in self._batches:
                raise ConflictError(f"批号 {bid} 已存在，拒收以保留原态")

            prepared: list[Sample] = []
            seen_in_batch: set[str | int] = set()
            dimension = self._dimension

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
                features = tuple(
                    _finite_number(x, f"样本 {sid} 特征[{i}]")
                    for i, x in enumerate(raw_features)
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

            # 校验通过，一次性提交。
            self._dimension = dimension
            self._batches[bid] = _Batch(
                batch_id=bid, sample_ids=[s.sample_id for s in prepared]
            )
            for sample in prepared:
                self._samples[sample.sample_id] = sample

            return {
                "batch_id": bid,
                "ingested": len(prepared),
                "library_size": len(self._samples),
            }

    def withdraw_batch(self, batch_id: Any) -> dict:
        bid = _batch_id(batch_id)
        with self._lock:
            batch = self._batches.get(bid)
            if batch is None:
                raise NotFoundError(f"批号 {bid} 不存在，状态未改变")
            for sid in batch.sample_ids:
                # 批号唯一且样本号全局唯一，删除的必然是本批样本。
                self._samples.pop(sid, None)
            del self._batches[bid]
            return {
                "batch_id": bid,
                "released": len(batch.sample_ids),
                "library_size": len(self._samples),
            }

    def list_batches(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "batch_id": b.batch_id,
                    "sample_count": len(b.sample_ids),
                    "sample_ids": list(b.sample_ids),
                }
                for b in self._batches.values()
            ]

    # ----- 评估 ----------------------------------------------------------- #

    def evaluate(self, session_id: Any) -> dict:
        if not isinstance(session_id, str) or not session_id:
            raise ValidationError("session_id 必须是非空字符串")

        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise NotFoundError(f"会话 {session_id} 不存在")
            version = self._versions[session.version_id]
            return self._evaluate_locked(session, version)

    def _evaluate_locked(self, session: Session, version: Version) -> dict:
        weights = version.weights
        temperature = version.temperature
        quota = session.sample_quota
        seed = session.seed

        samples = list(self._samples.values())

        result: dict[str, Any] = {
            "session_id": session.session_id,
            "version_id": version.version_id,
            "weights": list(weights),
            "temperature": temperature,
            "sample_quota": quota,
            "seed": seed,
            "library_size": len(samples),
            "empty": not samples,
            "estimate": None,
            "max_share": None,
            "rounds": [],
            "samples": [],
        }
        if not samples:
            # 空库置空。
            return result

        # 对数域权重，全程不出现朴素 exp(大数)。
        # 特征/温度的极端组合可能产生 ±inf（float 上限外的真极端样例），
        # 这里显式赋予极限语义：+inf 权重占满，-inf 权重为零。
        log_weights: list[float] = []
        for sample in samples:
            dot = math.fsum(
                w * x for w, x in zip(weights, sample.features)
            )
            log_weights.append(dot / temperature - sample.old_log_prob)

        positive_inf_idx = [
            i for i, lw in enumerate(log_weights) if math.isinf(lw) and lw > 0
        ]
        if positive_inf_idx:
            shares = [0.0] * len(samples)
            each = 1.0 / len(positive_inf_idx)
            for i in positive_inf_idx:
                shares[i] = each
        elif all(math.isinf(lw) and lw < 0 for lw in log_weights):
            # 全部权重为零：退化为均匀复审序，估值取回报均值。
            shares = [1.0 / len(samples)] * len(samples)
        else:
            log_total = _log_sum_exp(
                [lw for lw in log_weights if not math.isinf(lw)]
            )
            shares = [
                0.0 if math.isinf(lw) and lw < 0 else math.exp(lw - log_total)
                for lw in log_weights
            ]
            # 浮点兜底：归一化后求和严格贴近 1。
            share_sum = math.fsum(shares)
            if share_sum and share_sum != 1.0:
                shares = [p / share_sum for p in shares]

        estimate = math.fsum(
            p * sample.reward for p, sample in zip(shares, samples)
        )
        max_share = max(shares)

        # Efraimidis–Spirakis 加权无放回抽样：键 key_i = u_i^(1/w_i)，
        # 其中 w_i = exp(log_w_i) 是【未归一化】权重。
        # 按 ln(-ln u_i) - log_w_i 降序比较，只依赖样本自身与种子，
        # 与在库其它样本完全无关 →
        #   1) 增撤其它批次时留存样本相对次序逐位不变；
        #   2) 所有 log_w_i 同加常数（旧对数概率整体平移）时次序严格不变；
        #   3) 对数域比较，低温大动态范围也不会上下溢。
        # ±inf 权重给出确定性分组：+inf 组在前、有限组居中、-inf 组垫后。
        ranked: list[tuple[int, float, str, int]] = []
        for idx, (sample, lw) in enumerate(zip(samples, log_weights)):
            u = _unit_uniform(seed, sample.sample_id)
            sid_text = str(sample.sample_id)
            if math.isinf(lw) and lw > 0:
                # +inf 权重内部等价于均匀抽取：u 升序。
                ranked.append((0, u, sid_text, idx))
            elif math.isinf(lw) and lw < 0:
                # 零权重样本只能排在最后，组内按样本号确定序。
                ranked.append((2, 0.0, sid_text, idx))
            else:
                base = math.log(-math.log(u)) - lw
                ranked.append((1, -base, sid_text, idx))
        ranked.sort(key=lambda quadruple: (quadruple[0], quadruple[1], quadruple[2]))

        picked = ranked[:quota]
        remaining_sum = math.fsum(shares)
        rounds: list[dict[str, Any]] = []
        for round_no, (_group, _key, _sid, idx) in enumerate(picked, start=1):
            conditional = shares[idx] / remaining_sum if remaining_sum > 0 else None
            rounds.append(
                {
                    "round": round_no,
                    "sample_id": samples[idx].sample_id,
                    "share": shares[idx],
                    "conditional_share": conditional,
                    "reward": samples[idx].reward,
                }
            )
            remaining_sum -= shares[idx]

        per_sample = [
            {
                "sample_id": sample.sample_id,
                "features": list(sample.features),
                "old_log_prob": sample.old_log_prob,
                "reward": sample.reward,
                # JSON 不支持 ±Infinity 字面量：非有限对数权重以字符串下发。
                "log_weight": lw if math.isfinite(lw) else _infinity_label(lw),
                "share": share,
            }
            for sample, lw, share in sorted(
                zip(samples, log_weights, shares),
                key=lambda triple: -triple[2],
            )
        ]

        result.update(
            estimate=estimate,
            max_share=max_share,
            rounds=rounds,
            samples=per_sample,
        )
        return result

    # ----- 调试 / 演示 ---------------------------------------------------- #

    def reset(self) -> dict:
        with self._lock:
            self._versions.clear()
            self._sessions.clear()
            self._batches.clear()
            self._samples.clear()
            self._dimension = None
            self._version_seq = 0
            self._session_seq = 0
            return {"status": "ok"}

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "dimension": self._dimension,
                "library_size": len(self._samples),
                "versions": self.list_versions(),
                "sessions": self.list_sessions(),
                "batches": self.list_batches(),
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
