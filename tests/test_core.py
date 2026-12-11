"""核心引擎测试：数值样例、不变量、拒收原态、复审序性质。"""

from __future__ import annotations

import json
import math
import time
import unittest

from app.core import (
    ConflictError,
    NotFoundError,
    Store,
    ValidationError,
)


def _sample(sid, features, old_log_prob, reward):
    return {
        "sample_id": sid,
        "features": features,
        "old_log_prob": old_log_prob,
        "reward": reward,
    }


def _spec_samples():
    """题目给定的三样本极端低温样例。"""
    return [
        _sample("s1", [-1], 200, 1),
        _sample("s2", [-1], 200, 2),
        _sample("s3", [-1], 201, 5),
    ]


def _spec_store(old_log_probs=(200, 200, 201), weights=(1,), temperature=0.001):
    store = Store()
    version = store.publish_version(list(weights), temperature)
    session = store.create_session(version["version_id"], 3, 42)
    samples = [
        _sample(sid, [-1], lp, reward)
        for sid, lp, reward in zip(("s1", "s2", "s3"), old_log_probs, (1, 2, 5))
    ]
    store.ingest_batch("b1", samples)
    return store, session["session_id"]


class NumericExampleTests(unittest.TestCase):
    def test_spec_numbers(self):
        store, session_id = _spec_store()
        result = store.evaluate(session_id)
        self.assertAlmostEqual(result["estimate"], 2.043768, delta=1e-5)
        self.assertAlmostEqual(result["max_share"], 0.422319, delta=1e-5)
        # 精确值一并锁定。
        self.assertAlmostEqual(result["estimate"], 2.0437684122393724, places=12)
        self.assertAlmostEqual(result["max_share"], 0.4223187982515182, places=12)
        # 占比和为 1。
        self.assertAlmostEqual(
            math.fsum(item["share"] for item in result["samples"]), 1.0, places=12
        )
        self.assertEqual(len(result["rounds"]), 3)
        self.assertEqual([row["round"] for row in result["rounds"]], [1, 2, 3])


class InvarianceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        store, session_id = _spec_store()
        cls.baseline = store.evaluate(session_id)

    def _assert_invariant(self, result):
        base_order = [row["sample_id"] for row in self.baseline["rounds"]]
        order = [row["sample_id"] for row in result["rounds"]]
        self.assertEqual(order, base_order, "复审序必须不变")
        self.assertLessEqual(
            abs(result["estimate"] - self.baseline["estimate"]), 1e-12
        )
        self.assertLessEqual(
            abs(result["max_share"] - self.baseline["max_share"]), 1e-12
        )
        for row_a, row_b in zip(self.baseline["rounds"], result["rounds"]):
            self.assertLessEqual(abs(row_a["share"] - row_b["share"]), 1e-12)

    def test_weights_and_temperature_scaled_by_1000(self):
        store, session_id = _spec_store(weights=(1000,), temperature=1.0)
        self._assert_invariant(store.evaluate(session_id))

    def test_old_log_prob_plus_1000(self):
        store, session_id = _spec_store((1200, 1200, 1201))
        self._assert_invariant(store.evaluate(session_id))

    def test_old_log_prob_minus_1000(self):
        # 朴素 exp 在此会上溢到 inf，验证对数域实现不受影响。
        # 注意平移必须一致：200-1000=-800，201-1000=-799。
        store, session_id = _spec_store((-800, -800, -799))
        self._assert_invariant(store.evaluate(session_id))

    def test_extreme_overflow_pressure(self):
        store = Store()
        version = store.publish_version([1], 1e-9)
        session = store.create_session(version["version_id"], 5, 7)
        store.ingest_batch(
            "extreme",
            [
                _sample(f"e{i}", [1e300], lp, i)
                for i, lp in enumerate(
                    [-1e308, 1e308, -1e300, 1e300, 0.0]
                )
            ],
        )
        result = store.evaluate(session["session_id"])
        self.assertTrue(math.isfinite(result["estimate"]))
        self.assertTrue(math.isfinite(result["max_share"]))
        for item in result["samples"]:
            self.assertTrue(math.isfinite(item["share"]))
            self.assertGreaterEqual(item["share"], 0.0)
        self.assertAlmostEqual(
            math.fsum(item["share"] for item in result["samples"]), 1.0, places=12
        )
        self.assertEqual(len(result["rounds"]), 5)


class SplitAndWithdrawalTests(unittest.TestCase):
    @staticmethod
    def _six_samples():
        return [
            _sample(f"k{i}", [float(i - 3)], (i % 3) * 7.3 - 5.0, float(i * i))
            for i in range(6)
        ]

    def _fresh_pair(self, quota):
        store = Store()
        version = store.publish_version([0.5], 0.7)
        session = store.create_session(version["version_id"], quota, 99)
        return store, session["session_id"]

    def test_split_batch_reorder_gives_identical_result(self):
        data = self._six_samples()
        store_a, sid_a = self._fresh_pair(4)
        store_a.ingest_batch("all", data)
        result_a = store_a.evaluate(sid_a)

        store_b, sid_b = self._fresh_pair(4)
        # 故意打乱提交顺序并拆成三批。
        store_b.ingest_batch("p1", [data[5], data[0]])
        store_b.ingest_batch("p2", [data[3], data[1], data[4]])
        store_b.ingest_batch("p3", [data[2]])
        result_b = store_b.evaluate(sid_b)

        self.assertEqual(
            [row["sample_id"] for row in result_a["rounds"]],
            [row["sample_id"] for row in result_b["rounds"]],
        )
        self.assertAlmostEqual(result_a["estimate"], result_b["estimate"], places=14)
        self.assertAlmostEqual(result_a["max_share"], result_b["max_share"], places=14)

    def test_withdraw_then_reingest_zero_drift_restoration(self):
        data = self._six_samples()
        store, session_id = self._fresh_pair(4)
        store.ingest_batch("all", data)
        before = store.evaluate(session_id)

        store.withdraw_batch("all")
        self.assertEqual(store.evaluate(session_id)["empty"], True)
        store.ingest_batch("all", data)
        after = store.evaluate(session_id)

        self.assertEqual(
            [row["sample_id"] for row in before["rounds"]],
            [row["sample_id"] for row in after["rounds"]],
        )
        self.assertEqual(before["estimate"], after["estimate"])
        self.assertEqual(before["max_share"], after["max_share"])

    def test_withdraw_unselected_batch_keeps_drawn_order(self):
        data = self._six_samples()
        # quota=1 时复审序首位为 k2（core 批），extra 批确定未入选。
        store, session_id = self._fresh_pair(1)
        store.ingest_batch("core", data[:4])
        store.ingest_batch("extra", data[4:])
        before = store.evaluate(session_id)
        drawn = [row["sample_id"] for row in before["rounds"]]
        self.assertEqual(drawn, ["k2"])
        # 先确认 extra 批确实未入选（否则本测试前提不成立）。
        extra_ids = {sample["sample_id"] for sample in data[4:]}
        self.assertTrue(extra_ids.isdisjoint(drawn))

        store.withdraw_batch("extra")
        after = store.evaluate(session_id)
        self.assertEqual(
            drawn, [row["sample_id"] for row in after["rounds"]]
        )
        # 撤回后样本号被释放，可以重新使用。
        store.ingest_batch("extra2", [data[4]])
        self.assertEqual(store.evaluate(session_id)["library_size"], 5)

    def test_small_batch_cost_independent_of_library_size(self):
        store = Store()
        store.publish_version([1.0], 1.0)
        store.ingest_batch(
            "big",
            [
                _sample(f"g{i}", [1.0], 0.0, 1.0)
                for i in range(20000)
            ],
        )
        tiny = [_sample("z1", [1.0], 0.0, 1.0)]
        start = time.perf_counter()
        store.ingest_batch("small", tiny)
        ingest_seconds = time.perf_counter() - start
        start = time.perf_counter()
        store.withdraw_batch("small")
        withdraw_seconds = time.perf_counter() - start
        # 宽松上限：增撤小批不应出现与在库规模相关的线性开销。
        self.assertLess(ingest_seconds, 0.05)
        self.assertLess(withdraw_seconds, 0.05)


class RejectionTests(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        version = self.store.publish_version([1.0, 2.0], 1.0)
        self.store.create_session(version["version_id"], 2, 1)

    def _snapshot(self):
        return self.store.snapshot()

    def test_duplicate_batch_id_rejected_keeps_state(self):
        good = [_sample("a", [1.0, 2.0], 0.0, 1.0)]
        self.store.ingest_batch("b1", good)
        before = self._snapshot()
        with self.assertRaises(ConflictError):
            self.store.ingest_batch("b1", good)
        self.assertEqual(self._snapshot(), before)

    def test_duplicate_sample_id_rejected_keeps_state(self):
        self.store.ingest_batch("b1", [_sample("a", [1.0, 2.0], 0.0, 1.0)])
        before = self._snapshot()
        with self.assertRaises(ConflictError):
            self.store.ingest_batch(
                "b2",
                [
                    _sample("a", [1.0, 2.0], 0.0, 1.0),
                    _sample("c", [1.0, 2.0], 0.0, 1.0),
                ],
            )
        self.assertEqual(self._snapshot(), before)
        self.assertNotIn("b2", [b["batch_id"] for b in self.store.list_batches()])

    def test_in_batch_duplicate_rejected_keeps_state(self):
        before = self._snapshot()
        with self.assertRaises(ValidationError):
            self.store.ingest_batch(
                "b2",
                [
                    _sample("x", [1.0, 2.0], 0.0, 1.0),
                    _sample("x", [3.0, 4.0], 0.0, 1.0),
                ],
            )
        self.assertEqual(self._snapshot(), before)

    def test_bad_dimension_rejected_keeps_state(self):
        before = self._snapshot()
        with self.assertRaises(ValidationError):
            self.store.ingest_batch(
                "b2", [_sample("x", [1.0], 0.0, 1.0)]
            )
        self.assertEqual(self._snapshot(), before)

    def test_non_finite_rejected_keeps_state(self):
        before = self._snapshot()
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValidationError):
                self.store.ingest_batch(
                    f"bad-{bad}",
                    [_sample("x", [1.0, bad], 0.0, 1.0)],
                )
        self.assertEqual(self._snapshot(), before)

    def test_missing_fields_rejected_keeps_state(self):
        before = self._snapshot()
        with self.assertRaises(ValidationError):
            self.store.ingest_batch("b2", [{"sample_id": "x"}])
        self.assertEqual(self._snapshot(), before)

    def test_atomicity_none_of_batch_lands(self):
        before = self._snapshot()
        with self.assertRaises(ValidationError):
            self.store.ingest_batch(
                "b2",
                [
                    _sample("ok1", [1.0, 2.0], 0.0, 1.0),
                    _sample("ok2", [1.0, 2.0], 0.0, 1.0),
                    _sample("ok3", [1.0], 0.0, 1.0),  # 维度错误
                ],
            )
        self.assertEqual(self._snapshot(), before)

    def test_withdraw_unknown_batch_keeps_state(self):
        before = self._snapshot()
        with self.assertRaises(NotFoundError):
            self.store.withdraw_batch("nope")
        self.assertEqual(self._snapshot(), before)


class VersionAndSessionTests(unittest.TestCase):
    def test_new_version_does_not_change_old_session(self):
        store = Store()
        v1 = store.publish_version([1.0], 1.0)
        session = store.create_session(v1["version_id"], 2, 5)
        store.ingest_batch(
            "b1",
            [
                _sample("a", [1.0], 0.0, 1.0),
                _sample("b", [2.0], 0.0, 2.0),
            ],
        )
        before = store.evaluate(session["session_id"])

        v2 = store.publish_version([10.0], 0.25)
        self.assertEqual(v2["version_id"], "v2")
        after = store.evaluate(session["session_id"])
        self.assertEqual(after["version_id"], "v1")
        self.assertEqual(after["weights"], [1.0])
        self.assertEqual(after["temperature"], 1.0)
        self.assertEqual(before["rounds"], after["rounds"])
        self.assertEqual(before["estimate"], after["estimate"])

    def test_version_ids_monotonic(self):
        store = Store()
        ids = [store.publish_version([1.0], 1.0)["version_id"] for _ in range(3)]
        self.assertEqual(ids, ["v1", "v2", "v3"])

    def test_temperature_must_be_positive(self):
        store = Store()
        for bad in (0, -1.0):
            with self.assertRaises(ValidationError):
                store.publish_version([1.0], bad)

    def test_quota_must_be_positive_integer(self):
        store = Store()
        version = store.publish_version([1.0], 1.0)
        for bad in (0, -1, 1.5, "2"):
            with self.assertRaises(ValidationError):
                store.create_session(version["version_id"], bad, 1)

    def test_unknown_version_and_session(self):
        store = Store()
        with self.assertRaises(NotFoundError):
            store.create_session("v99", 1, 1)
        with self.assertRaises(NotFoundError):
            store.evaluate("s99")

    def test_quota_larger_than_library_returns_all(self):
        store, session_id = _spec_store()
        store_2 = Store()
        version = store_2.publish_version([1], 0.001)
        session = store_2.create_session(version["version_id"], 100, 42)
        store_2.ingest_batch("b1", _spec_samples())
        result = store_2.evaluate(session["session_id"])
        self.assertEqual(len(result["rounds"]), 3)


class EmptyLibraryTests(unittest.TestCase):
    def test_empty_library_blank_fields(self):
        store = Store()
        version = store.publish_version([1.0], 1.0)
        session = store.create_session(version["version_id"], 3, 1)
        result = store.evaluate(session["session_id"])
        self.assertTrue(result["empty"])
        self.assertIsNone(result["estimate"])
        self.assertIsNone(result["max_share"])
        self.assertEqual(result["rounds"], [])
        self.assertEqual(result["samples"], [])

    def test_repopulate_after_full_withdrawal(self):
        store, session_id = _spec_store()
        store.withdraw_batch("b1")
        self.assertTrue(store.evaluate(session_id)["empty"])
        store.ingest_batch("b1", _spec_samples())
        result = store.evaluate(session_id)
        self.assertFalse(result["empty"])
        self.assertAlmostEqual(result["estimate"], 2.0437684122393724, places=12)


class ExtremeWeightSemanticsTests(unittest.TestCase):
    def test_all_zero_weights_degrades_to_uniform(self):
        # 所有 log_weight 均为 -inf（旧对数概率为 +inf 级别的极端值）。
        store = Store()
        version = store.publish_version([1.0], 1.0)
        session = store.create_session(version["version_id"], 3, 3)
        store.ingest_batch(
            "b1",
            [
                _sample("a", [1.0], 1e308, 1.0),
                _sample("b", [1.0], 1e308, 3.0),
            ],
        )
        result = store.evaluate(session["session_id"])
        self.assertTrue(math.isfinite(result["estimate"]))
        self.assertEqual(result["max_share"], 0.5)
        self.assertEqual([row["share"] for row in result["rounds"]], [0.5, 0.5])
        self.assertAlmostEqual(result["estimate"], 2.0)

    def test_positive_inf_weights_dominate(self):
        store = Store()
        version = store.publish_version([1.0], 1e-9)
        session = store.create_session(version["version_id"], 4, 5)
        store.ingest_batch(
            "b1",
            [
                _sample("hot1", [1e300], 0.0, 7.0),   # log_w = +inf
                _sample("hot2", [1e300], 0.0, 9.0),   # log_w = +inf
                _sample("cold", [1.0], 0.0, 100.0),   # 有限权重
            ],
        )
        result = store.evaluate(session["session_id"])
        self.assertTrue(math.isfinite(result["estimate"]))
        self.assertEqual(result["max_share"], 0.5)
        first_two = {row["sample_id"] for row in result["rounds"][:2]}
        self.assertEqual(first_two, {"hot1", "hot2"})
        self.assertEqual(result["rounds"][2]["sample_id"], "cold")
        self.assertEqual(result["rounds"][2]["share"], 0.0)
        self.assertAlmostEqual(result["estimate"], 8.0)

    def test_evaluation_dto_is_strict_json_serializable(self):
        # 含 ±inf 对数权重时，DTO 仍必须能以 allow_nan=False 序列化。
        store = Store()
        version = store.publish_version([1.0], 1e-9)
        session = store.create_session(version["version_id"], 4, 5)
        store.ingest_batch(
            "b1",
            [
                _sample("hot1", [1e300], 0.0, 7.0),
                _sample("hot2", [1e300], 0.0, 9.0),
                _sample("cold", [1.0], 0.0, 100.0),
            ],
        )
        result = store.evaluate(session["session_id"])
        encoded = json.dumps(result, ensure_ascii=False, allow_nan=False)
        decoded = json.loads(encoded)
        labels = {item["sample_id"]: item["log_weight"] for item in decoded["samples"]}
        self.assertEqual(labels["hot1"], "Infinity")
        self.assertTrue(isinstance(labels["cold"], float))


class DeterminismTests(unittest.TestCase):
    def test_same_seed_same_order_different_seed_may_differ(self):
        def build(seed):
            store = Store()
            version = store.publish_version([0.5], 0.7)
            session = store.create_session(version["version_id"], 6, seed)
            store.ingest_batch(
                "b1",
                [
                    _sample(f"k{i}", [float(i)], float(i) * 0.3, float(i))
                    for i in range(6)
                ],
            )
            return [
                row["sample_id"]
                for row in store.evaluate(session["session_id"])["rounds"]
            ]

        self.assertEqual(build(123), build(123))
        # 不同种子应能产生不同次序（极大概率）。
        orders = {tuple(build(seed)) for seed in range(20)}
        self.assertGreater(len(orders), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class LimitTests(unittest.TestCase):
    """可选非负整数 limit：只裁剪明细，全库结果与复审序不变。"""

    @classmethod
    def setUpClass(cls):
        cls.store, cls.session_id = _spec_store()
        cls.full = cls.store.evaluate(cls.session_id)

    def test_limit_truncates_detail_prefix(self):
        for limit in (0, 1, 2):
            result = self.store.evaluate(self.session_id, limit)
            self.assertEqual(result["limit"], limit)
            self.assertEqual(
                result["samples"],
                self.full["samples"][:limit],
                "明细必须是全量占比降序结果的前缀",
            )
            self.assertEqual(result["estimate"], self.full["estimate"])
            self.assertEqual(result["max_share"], self.full["max_share"])
            self.assertEqual(result["rounds"], self.full["rounds"])

    def test_limit_larger_than_library_returns_everything(self):
        result = self.store.evaluate(self.session_id, 10_000)
        self.assertEqual(result["samples"], self.full["samples"])
        self.assertEqual(result["estimate"], self.full["estimate"])

    def test_full_result_exposes_limit_none(self):
        self.assertIsNone(self.full["limit"])
        self.assertEqual(len(self.full["samples"]), 3)

    def test_invalid_limit_rejected(self):
        for bad in (-1, 1.0, 1.5, "3", True, False, [1], {}):
            with self.assertRaises(ValidationError):
                self.store.evaluate(self.session_id, bad)

    def test_limit_zero_on_empty_library(self):
        store = Store()
        version = store.publish_version([1.0], 1.0)
        session = store.create_session(version["version_id"], 2, 1)
        result = store.evaluate(session["session_id"], 0)
        self.assertTrue(result["empty"])
        self.assertEqual(result["samples"], [])
        self.assertIsNone(result["estimate"])


class ConcurrencyTests(unittest.TestCase):
    """写操作不等在途评估，且并发读写都只见已提交快照。"""

    @staticmethod
    def _build(size=4000, dim=64):
        store = Store()
        version = store.publish_version([1.0] * dim, 1.0)
        session = store.create_session(version["version_id"], 5, 11)
        batch = [
            _sample(f"g{i}", [(i * 7 + j) % 9 / 4 - 1 for j in range(dim)],
                    -i / 100.0, float(i % 10))
            for i in range(size)
        ]
        store.ingest_batch("base", batch)
        return store, session["session_id"]

    def test_writes_do_not_wait_for_inflight_evaluation(self):
        import threading

        store, session_id = self._build()
        store.evaluate(session_id)  # 预热缓存
        started = threading.Event()
        release = threading.Event()
        original = type(store)._analysis

        def slow_analysis(snap, version):
            started.set()
            release.wait(5)
            return original(snap, version)

        type(store)._analysis = staticmethod(slow_analysis)
        try:
            worker_result = {}
            worker = threading.Thread(
                target=lambda: worker_result.update(
                    store.evaluate(session_id, 5)
                )
            )
            worker.start()
            self.assertTrue(started.wait(5), "评估未能开始在途计算")
            # 评估被卡在慢路径时，写操作必须立即完成。
            started_at = time.perf_counter()
            store.ingest_batch(
                "tiny", [_sample("fresh", [0.0] * 64, 0.0, 1.0)]
            )
            store.withdraw_batch("tiny")
            elapsed = time.perf_counter() - started_at
            self.assertLess(elapsed, 0.5, "写操作不应对在途评估加锁等待")
            release.set()
            worker.join(10)
            self.assertFalse(worker.is_alive())
            # 在途评估捕获的是开始前的完整快照，其中的库大小必须是自洽的
            # 已提交值（4000），绝不能是写操作进行中的中间态。
            self.assertEqual(worker_result["library_size"], 4000,
                             "在途评估必须看到完整已提交快照")
            fresh = store.evaluate(session_id, 5)
            self.assertEqual(fresh["library_size"], 4000,
                             "评估结束后新快照应反映已撤回的临时批")
        finally:
            type(store)._analysis = staticmethod(original)
            release.set()

    def test_readers_never_see_partial_batch(self):
        import threading

        store, session_id = self._build(size=200)
        stop = threading.Event()
        errors = []

        def writer():
            index = 0
            while not stop.is_set():
                index += 1
                bid = f"w{index}"
                store.ingest_batch(
                    bid,
                    [_sample(f"n{index}", [0.0] * 64, 0.0, 1.0)],
                )
                store.withdraw_batch(bid)

        def reader():
            while not stop.is_set():
                result = store.evaluate(session_id, 3)
                size = result["library_size"]
                if size not in (200, 201):
                    errors.append(size)

        threads = [threading.Thread(target=writer),
                   threading.Thread(target=reader)]
        for thread in threads:
            thread.start()
        time.sleep(0.6)
        stop.set()
        for thread in threads:
            thread.join(10)
        self.assertEqual(errors, [], "评估读到了半提交的批大小")

    def test_inflight_withdrawal_does_not_error_and_frees_memory(self):
        import gc
        import threading
        import weakref

        store, session_id = self._build(size=1000)
        store.evaluate(session_id)
        original = type(store)._analysis
        started = threading.Event()
        release = threading.Event()

        def slow_analysis(snap, version):
            started.set()
            release.wait(5)
            return original(snap, version)

        type(store)._analysis = staticmethod(slow_analysis)
        try:
            outcome = {}

            def worker():
                try:
                    outcome["result"] = store.evaluate(session_id, 5)
                except Exception as exc:  # pragma: no cover - 失败即问题
                    outcome["error"] = exc

            thread = threading.Thread(target=worker)
            thread.start()
            self.assertTrue(started.wait(5))
            # 评估在途时撤回整批：不得报错，且不得阻塞。
            store.withdraw_batch("base")
            self.assertTrue(store.evaluate(session_id)["empty"])
            release.set()
            thread.join(10)
            self.assertNotIn("error", outcome, "在途撤回不应让评估报错")
            self.assertFalse(outcome["result"]["empty"],
                             "在途评估继续使用它开始时的已提交快照")
            self.assertEqual(outcome["result"]["library_size"], 1000)
        finally:
            type(store)._analysis = staticmethod(original)
            release.set()

        # 在途评估结束后，被撤回批次的样本内存应可回收。
        store.ingest_batch(
            "temp",
            [_sample(f"t{i}", [0.0] * 64, 0.0, 1.0) for i in range(500)],
        )
        refs = [
            weakref.ref(entry.sample.features)
            for entry in store._snapshot.entries
        ]
        self.assertTrue(all(ref() is not None for ref in refs))
        store.evaluate(session_id)
        store.withdraw_batch("temp")
        store.evaluate(session_id)
        gc.collect()
        self.assertTrue(
            all(ref() is None for ref in refs),
            "撤回后样本特征数组应被回收（内存释放）",
        )
        # 撤回后重新合入同一批号，评估恢复。
        store.ingest_batch(
            "base",
            [_sample(f"g{i}", [0.0] * 64, 0.0, 1.0) for i in range(10)],
        )
        self.assertEqual(store.evaluate(session_id)["library_size"], 10)


class SpecScenarioTests(unittest.TestCase):
    """题面 128 维 / 4 版号 / 3.2 万样本的端到端数值与 limit 契约。"""

    DIM = 128
    COUNT = 32000
    K = 1  # s1 对应 k=1

    @classmethod
    def setUpClass(cls):
        store = Store()
        for k in range(1, 5):
            weights = [((j * k % 17) - 8) / 8 for j in range(cls.DIM)]
            store.publish_version(weights, 0.5)
            store.create_session(f"v{k}", 32, 1)
        for b in range(8):
            store.ingest_batch(
                f"b{b}",
                [
                    _sample(
                        g,
                        [((3 * g + 5 * j) % 17) / 8 - 1 for j in range(cls.DIM)],
                        -g / 4096,
                        g % 10,
                    )
                    for g in range(b * 4000, (b + 1) * 4000)
                ],
            )
        cls.store = store

    def test_estimate_and_first_round_with_limit_50(self):
        result = self.store.evaluate("s1", 50)
        self.assertEqual(result["library_size"], self.COUNT)
        self.assertAlmostEqual(result["estimate"], 4.509393, delta=1e-6)
        self.assertEqual(result["rounds"][0]["sample_id"], 66)
        self.assertEqual(len(result["samples"]), 50)
        self.assertEqual(len(result["rounds"]), 32)

    def test_limit_does_not_change_whole_library_results(self):
        limited = self.store.evaluate("s1", 50)
        full = self.store.evaluate("s1")
        self.assertEqual(limited["estimate"], full["estimate"])
        self.assertEqual(limited["max_share"], full["max_share"])
        self.assertEqual(limited["rounds"], full["rounds"])
        self.assertEqual(full["samples"][:50], limited["samples"])
        self.assertEqual(len(full["samples"]), self.COUNT)

    def test_all_four_versions_evaluate(self):
        estimates = []
        for k in range(1, 5):
            result = self.store.evaluate(f"s{k}", 4)
            self.assertEqual(len(result["samples"]), 4)
            self.assertLessEqual(result["max_share"], 1.0)
            self.assertTrue(all(0.0 <= row["share"] <= 1.0
                                for row in result["rounds"]))
            estimates.append(result["estimate"])
        self.assertEqual(len(set(estimates)), 4)


class IncrementalCacheTests(unittest.TestCase):
    """增量继承的全库分析必须与从零重算给出同一结果（≤1e-9）。"""

    @staticmethod
    def _fresh(data, quota=4, seed=7):
        store = Store()
        version = store.publish_version([0.5, -0.25], 0.6)
        session = store.create_session(version["version_id"], quota, seed)
        store.ingest_batch("all", data)
        return store.evaluate(session["session_id"])

    def test_add_and_withdraw_match_fresh_recompute(self):
        data = [
            _sample(f"k{i}", [((i * 5 + j) % 7) / 4 - 1 for j in range(2)],
                    (i % 5) * 0.37 - 1.1, float(i % 3))
            for i in range(12)
        ]
        store = Store()
        version = store.publish_version([0.5, -0.25], 0.6)
        session = store.create_session(version["version_id"], 4, 7)
        store.ingest_batch("first", data[:8])
        before_add = store.evaluate(session["session_id"])
        store.ingest_batch("second", data[8:])
        after_add = store.evaluate(session["session_id"])

        fresh = self._fresh(data)
        self.assertEqual(
            [row["sample_id"] for row in after_add["rounds"]],
            [row["sample_id"] for row in fresh["rounds"]],
        )
        self.assertLessEqual(abs(after_add["estimate"] - fresh["estimate"]), 1e-9)
        self.assertLessEqual(
            abs(after_add["max_share"] - fresh["max_share"]), 1e-9
        )

        # 撤回后重算，与只含剩余样本的全新库一致。
        store.withdraw_batch("second")
        after_remove = store.evaluate(session["session_id"])
        fresh_subset = self._fresh(data[:8])
        self.assertEqual(after_remove["estimate"], before_add["estimate"])
        self.assertLessEqual(
            abs(after_remove["estimate"] - fresh_subset["estimate"]), 1e-9
        )
        # 条件占比随剩余库变化，但抽查次序必须与仅有前 8 条时逐位一致。
        self.assertEqual(
            [row["sample_id"] for row in after_remove["rounds"]],
            [row["sample_id"] for row in before_add["rounds"]],
        )

    def test_incremental_add_keeps_limit_prefix(self):
        data = [
            _sample(f"q{i}", [float(i % 4)], -i / 10.0, float(i % 6))
            for i in range(30)
        ]
        store = Store()
        version = store.publish_version([1.0], 1.0)
        session = store.create_session(version["version_id"], 5, 3)
        store.ingest_batch("base", data[:20])
        limited = store.evaluate(session["session_id"], 3)
        full = store.evaluate(session["session_id"])
        self.assertEqual(limited["samples"], full["samples"][:3])
        self.assertEqual(limited["estimate"], full["estimate"])
        self.assertEqual(limited["rounds"], full["rounds"])

        store.ingest_batch("more", data[20:])
        limited2 = store.evaluate(session["session_id"], 3)
        full2 = store.evaluate(session["session_id"])
        self.assertEqual(limited2["samples"], full2["samples"][:3])
        self.assertEqual(limited2["estimate"], full2["estimate"])
        self.assertEqual(limited2["rounds"], full2["rounds"])
        self.assertEqual(full2["library_size"], 30)
