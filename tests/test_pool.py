"""共享检查点池的单元测试：限额、挤出、补算、调额、并发与重启持久化。"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from app import ml
from app.pool import CheckpointPool, PoolEntry, PoolError, PoolLimitError


def weights_after(batches: int) -> np.ndarray:
    return ml.reference_uninterrupted(batches)


def make_pool(tmp_path, vectors=4, recompute=8) -> CheckpointPool:
    return CheckpointPool(
        pool_dir=str(tmp_path / "pool"),
        max_weight_vectors=vectors,
        max_recompute_batches=recompute,
    )


def write_n(pool: CheckpointPool, sid: str, n: int, batches: list[int]) -> None:
    for i, b in enumerate(batches, start=1):
        pool.write(
            session_id=sid,
            checkpoint_no=i,
            batches_trained=b,
            weights=weights_after(b),
            written_at_clock=b,
        )


# ---------------------------------------------------------------------------
# 基础存档与取档
# ---------------------------------------------------------------------------
def test_write_and_retrieve_stored_vector_no_recompute(tmp_path):
    pool = make_pool(tmp_path)
    pool.write(
        session_id="s1", checkpoint_no=1, batches_trained=3,
        weights=weights_after(3),
    )
    status = pool.status()
    assert status["effective_limits"] == {
        "max_weight_vectors": 4,
        "max_recompute_batches": 8,
    }
    assert status["stored_vectors"] == 1
    assert status["registered_entries"] == 1

    res = pool.retrieve("s1", 1)
    assert res.recompute_batches == 0
    assert res.basis == "stored"
    assert np.array_equal(res.weights, weights_after(3))


def test_retrieve_unknown_session_or_no_raises(tmp_path):
    pool = make_pool(tmp_path)
    with pytest.raises(PoolError):
        pool.retrieve("nope", 1)
    pool.write(
        session_id="s1", checkpoint_no=1, batches_trained=2,
        weights=weights_after(2),
    )
    with pytest.raises(PoolError):
        pool.retrieve("s1", 2)


def test_duplicate_write_rejected(tmp_path):
    pool = make_pool(tmp_path)
    pool.write(
        session_id="s1", checkpoint_no=1, batches_trained=2,
        weights=weights_after(2),
    )
    with pytest.raises(PoolError):
        pool.write(
            session_id="s1", checkpoint_no=1, batches_trained=2,
            weights=weights_after(2),
        )
    # 旧档保留，实存份数不变。
    assert pool.stored_count() == 1


# ---------------------------------------------------------------------------
# 挤出与补算
# ---------------------------------------------------------------------------
def test_eviction_recomputes_from_initial_or_earlier_base(tmp_path):
    # 只保留 2 份向量，补算上限 8 批。
    pool = make_pool(tmp_path, vectors=2, recompute=8)
    write_n(pool, "s1", 4, [2, 4, 6, 8])
    status = pool.status()
    assert status["stored_vectors"] == 2
    assert status["registered_entries"] == 4
    stored = [e["checkpoint_no"] for e in status["entries"] if e["stored"]]
    # 最早的 1、2 号被挤出，3、4 号保留。
    assert stored == [3, 4]

    # 被挤出的是更早档，仍落盘的 3、4 号覆盖批次更多，训练只能向前
    # 重放、不可反向回退，因此基点只能是固定初始权重。
    res1 = pool.retrieve("s1", 1)
    assert res1.recompute_batches == 2
    assert res1.basis == "initial"
    assert np.array_equal(res1.weights, weights_after(2))

    res2 = pool.retrieve("s1", 2)
    assert res2.recompute_batches == 4
    assert res2.basis == "initial"
    assert np.array_equal(res2.weights, weights_after(4))

    # 直接命中落盘档不补算。
    res3 = pool.retrieve("s1", 3)
    assert res3.recompute_batches == 0 and res3.basis == "stored"


def test_recompute_from_earlier_stored_base_cross_session(tmp_path):
    # “池内较早的权重”作为补算基点：同一会话内被挤出的总是较早档，
    # 因此该路径出现在——池里恰好留有同会话、覆盖批次更少的落盘档
    # （这里通过两个会话交错写入构造稳定场景）。
    pool = make_pool(tmp_path, vectors=2, recompute=12)
    # s1 先写 2 批的档并始终保留；s2 随后连续写三档把向量名额占满。
    pool.write(
        session_id="s1", checkpoint_no=1, batches_trained=2,
        weights=weights_after(2),
    )
    write_n(pool, "s2", 3, [4, 6, 8])
    entries = {(e["session_id"], e["checkpoint_no"]): e
               for e in pool.status()["entries"]}
    # 落盘的是 s2 的 2、3 号；s2 的 1 号（4 批）被挤出。
    assert entries[("s2", 1)]["stored"] is False
    assert entries[("s2", 2)]["stored"] is True
    # s2/1 没有同会话更早的落盘基点（只有覆盖更多批次的 2、3 号），
    # 只能从初始权重补 4 批。
    res = pool.retrieve("s2", 1)
    assert res.basis == "initial"
    assert res.recompute_batches == 4
    assert np.array_equal(res.weights, weights_after(4))

    # 直接验证“较早落盘档 -> 较晚档”的补算路径：手工构造一个
    # 覆盖批次更少的同会话落盘基点（s3/1 = 3 批），再登记一个
    # 不落盘的 s3/2（5 批）。
    pool.write(
        session_id="s3", checkpoint_no=1, batches_trained=3,
        weights=weights_after(3),
    )
    # 通过降额把 s3/1 挤出后再升额无法恢复文件；改为直接在新池验证。
    fresh = make_pool(tmp_path / "fresh", vectors=2, recompute=10)
    fresh.write(
        session_id="s3", checkpoint_no=1, batches_trained=3,
        weights=weights_after(3),
    )
    fresh.write(
        session_id="s3", checkpoint_no=2, batches_trained=5,
        weights=weights_after(5),
    )
    # 手工把 2 号标记为挤出（模拟限额外的补算登记），保留 1 号落盘。
    e2 = fresh.get_entry("s3", 2)
    fresh._entries[e2.key] = PoolEntry(
        e2.session_id, e2.checkpoint_no, e2.batches_trained, False,
        e2.written_at_clock,
    )
    fresh._persist_state_locked()
    fresh._safe_remove(fresh._weight_path(e2))
    res2 = fresh.retrieve("s3", 2)
    assert res2.basis == "checkpoint:1"
    assert res2.recompute_batches == 2
    assert np.array_equal(res2.weights, weights_after(5))


def test_initial_basis_when_no_earlier_stored(tmp_path):
    # 同会话所有仍落盘的档都覆盖更多批次时，基点退化为固定初始权重。
    pool = make_pool(tmp_path, vectors=1, recompute=10)
    write_n(pool, "s1", 2, [1, 8])
    res = pool.retrieve("s1", 1)
    assert res.basis == "initial"
    assert res.recompute_batches == 1
    assert np.array_equal(res.weights, weights_after(1))


def test_retrieve_recompute_cost_visible_in_status(tmp_path):
    pool = make_pool(tmp_path, vectors=1, recompute=10)
    write_n(pool, "s1", 3, [3, 5, 7])
    entries = {e["checkpoint_no"]: e for e in pool.status()["entries"]}
    assert entries[1]["stored"] is False
    # 落盘的 3 号（7 批）覆盖批次更多，不能反向回退；被挤出的 1、2 号
    # 都只能从固定初始权重向前重放。
    assert entries[1]["retrieval_recompute_batches"] == 3
    assert entries[2]["retrieval_recompute_batches"] == 5
    assert entries[3]["retrieval_recompute_batches"] == 0


def test_write_rejected_when_recompute_cap_would_be_breached(tmp_path):
    # 1 份向量、补算上限 2 批：
    # 第 2 次写入时挤出 1 号档；1 号档（6 批）从初始补算需 6 批 > 2 => 拒绝。
    pool = make_pool(tmp_path, vectors=1, recompute=2)
    pool.write(
        session_id="s1", checkpoint_no=1, batches_trained=6,
        weights=weights_after(6),
    )
    with pytest.raises(PoolLimitError):
        pool.write(
            session_id="s1", checkpoint_no=2, batches_trained=7,
            weights=weights_after(7),
        )
    # 旧档与限额保留。
    assert pool.stored_count() == 1
    assert pool.effective_limits() == {
        "max_weight_vectors": 1,
        "max_recompute_batches": 2,
    }
    res = pool.retrieve("s1", 1)
    assert res.recompute_batches == 0
    assert np.array_equal(res.weights, weights_after(6))


def test_retrieve_fails_when_cost_exceeds_cap(tmp_path):
    # 落盘最新档（8 批），1 号档（4 批）被挤出；其取回成本为 4 批。
    pool = make_pool(tmp_path, vectors=1, recompute=10)
    write_n(pool, "s1", 2, [4, 8])
    # 直接把补算限额调到 3：1 号档取回成本 4 > 3，调额被拒，
    # 随后的手动降登记场景用于验证取档本身的 409 行为。
    with pytest.raises(PoolLimitError):
        pool.adjust_limits(max_recompute_batches=3)

    # 用独立池构造“补算限额 3 且旧档已登记为挤出”的稳定状态：
    # 先在宽松限额下挤出，再收紧；收紧被拒时改用直接构造的登记。
    tight = make_pool(tmp_path / "tight", vectors=1, recompute=3)
    tight.write(
        session_id="s1", checkpoint_no=2, batches_trained=8,
        weights=weights_after(8),
    )
    tight._entries[("s1", 1)] = PoolEntry(
        session_id="s1", checkpoint_no=1, batches_trained=4, stored=False,
    )
    tight._persist_state_locked()
    with pytest.raises(PoolLimitError):
        tight.retrieve("s1", 1)
    # 落盘档仍可取。
    res = tight.retrieve("s1", 2)
    assert res.recompute_batches == 0


def test_eviction_picks_earliest_safe_entry(tmp_path):
    pool = make_pool(tmp_path, vectors=2, recompute=12)
    write_n(pool, "s1", 4, [2, 4, 6, 8])
    stored = [e["checkpoint_no"] for e in pool.status()["entries"] if e["stored"]]
    # 最早的 1、2 号被挤出，3、4 号保留。
    assert stored == [3, 4]


def test_sessions_are_independent_for_recompute_basis(tmp_path):
    pool = make_pool(tmp_path, vectors=10, recompute=10)
    write_n(pool, "s1", 3, [4, 6, 8])
    write_n(pool, "s2", 2, [3, 5])
    # 降额到 3 份：保留 s1 的 3 号与 s2 的 1、2 号；s1 的 1、2 号被挤出。
    pool.adjust_limits(max_weight_vectors=3)
    entries = pool.status()["entries"]
    stored = {(e["session_id"], e["checkpoint_no"]) for e in entries if e["stored"]}
    assert stored == {("s1", 3), ("s2", 1), ("s2", 2)}
    # s1 被挤出的档没有同会话、覆盖批次更少的落盘基点（s1/3 覆盖 8 批），
    # 只能从初始权重补算；s2 即便有覆盖 3、5 批的落盘档也不得跨会话借用。
    res2 = pool.retrieve("s1", 2)
    assert res2.basis == "initial"
    assert res2.recompute_batches == 6
    assert np.array_equal(res2.weights, weights_after(6))
    res1 = pool.retrieve("s1", 1)
    assert res1.basis == "initial"
    assert res1.recompute_batches == 4
    assert np.array_equal(res1.weights, weights_after(4))
    # s2 的档不受影响，直接命中。
    assert pool.retrieve("s2", 1).basis == "stored"


# ---------------------------------------------------------------------------
# 调额
# ---------------------------------------------------------------------------
def test_adjust_limits_down_evicts_and_keeps_retrievability(tmp_path):
    pool = make_pool(tmp_path, vectors=4, recompute=8)
    write_n(pool, "s1", 4, [2, 4, 6, 8])
    limits = pool.adjust_limits(max_weight_vectors=2)
    assert limits["max_weight_vectors"] == 2
    assert pool.stored_count() == 2
    for no in range(1, 5):
        res = pool.retrieve("s1", no)
        assert np.array_equal(res.weights, weights_after(2 * no))


def test_adjust_recompute_cap_down_rejected_when_unretrievable(tmp_path):
    pool = make_pool(tmp_path, vectors=1, recompute=10)
    write_n(pool, "s1", 2, [5, 8])  # 1 号档取回成本 = min(5, 3) = 3
    before = pool.effective_limits()
    with pytest.raises(PoolLimitError):
        pool.adjust_limits(max_recompute_batches=2)
    # 生效限额不变、旧档不动。
    assert pool.effective_limits() == before
    assert pool.stored_count() == 1


def test_adjust_limits_up_never_evicts(tmp_path):
    pool = make_pool(tmp_path, vectors=2, recompute=10)
    write_n(pool, "s1", 2, [1, 2])
    pool.adjust_limits(max_weight_vectors=5, max_recompute_batches=12)
    assert pool.stored_count() == 2
    assert pool.effective_limits() == {
        "max_weight_vectors": 5,
        "max_recompute_batches": 12,
    }


def test_zero_vector_cap_rejects_first_write(tmp_path):
    pool = make_pool(tmp_path, vectors=0, recompute=5)
    with pytest.raises(PoolLimitError):
        pool.write(
            session_id="s1", checkpoint_no=1, batches_trained=1,
            weights=weights_after(1),
        )
    assert pool.status()["registered_entries"] == 0


# ---------------------------------------------------------------------------
# 失败时保留旧状态
# ---------------------------------------------------------------------------
def test_rejected_write_keeps_old_entries_and_limits(tmp_path):
    pool = make_pool(tmp_path, vectors=1, recompute=2)
    pool.write(
        session_id="s1", checkpoint_no=1, batches_trained=6,
        weights=weights_after(6),
    )
    with pytest.raises(PoolLimitError):
        pool.write(
            session_id="s1", checkpoint_no=2, batches_trained=9,
            weights=weights_after(9),
        )
    assert pool.stored_count() == 1
    # 磁盘上没有孤儿权重文件。
    files = list((tmp_path / "pool" / "weights").iterdir())
    assert len(files) == 1


def test_rejected_adjustment_keeps_old_limits_and_files(tmp_path):
    pool = make_pool(tmp_path, vectors=2, recompute=10)
    write_n(pool, "s1", 2, [5, 9])
    files_before = sorted(p.name for p in (tmp_path / "pool" / "weights").iterdir())
    # 降到 1 份向量 + 补算 1 批：1 号档最少补算 5 批 => 拒绝。
    with pytest.raises(PoolLimitError):
        pool.adjust_limits(max_weight_vectors=1, max_recompute_batches=1)
    assert pool.effective_limits()["max_weight_vectors"] == 2
    assert pool.stored_count() == 2
    files_after = sorted(p.name for p in (tmp_path / "pool" / "weights").iterdir())
    assert files_after == files_before


# ---------------------------------------------------------------------------
# 重启持久化
# ---------------------------------------------------------------------------
def test_state_and_limits_survive_restart(tmp_path):
    pool = make_pool(tmp_path, vectors=2, recompute=8)
    write_n(pool, "s1", 4, [2, 4, 6, 8])
    pool.adjust_limits(max_recompute_batches=6)

    reborn = CheckpointPool(
        pool_dir=str(tmp_path / "pool"),
        max_weight_vectors=99,  # 构造默认值应被 state.json 覆盖
        max_recompute_batches=99,
    )
    assert reborn.effective_limits() == {
        "max_weight_vectors": 2,
        "max_recompute_batches": 6,
    }
    assert reborn.stored_count() == 2
    # 被挤出的旧档重启后仍可补算取回，且权重逐元素正确。
    res = reborn.retrieve("s1", 1)
    assert np.array_equal(res.weights, weights_after(2))
    assert res.recompute_batches == 2  # 基点 3 号（6 批）


def test_orphan_file_cleaned_on_restart(tmp_path):
    pool = make_pool(tmp_path, vectors=4, recompute=8)
    pool.write(
        session_id="s1", checkpoint_no=1, batches_trained=2,
        weights=weights_after(2),
    )
    weights_dir = tmp_path / "pool" / "weights"
    orphan = weights_dir / "ghost_cp001.npz"
    orphan.write_bytes(b"not a real npz")
    CheckpointPool(
        pool_dir=str(tmp_path / "pool"),
        max_weight_vectors=4,
        max_recompute_batches=8,
    )
    assert not orphan.exists()


def test_corrupt_weight_file_downgrades_to_recompute(tmp_path):
    pool = make_pool(tmp_path, vectors=2, recompute=10)
    write_n(pool, "s1", 2, [2, 4])
    target = tmp_path / "pool" / "weights" / "s1_cp001.npz"
    target.write_bytes(b"corrupt")
    reborn = CheckpointPool(
        pool_dir=str(tmp_path / "pool"),
        max_weight_vectors=2,
        max_recompute_batches=10,
    )
    entry = reborn.get_entry("s1", 1)
    assert entry.stored is False
    res = reborn.retrieve("s1", 1)
    assert res.recompute_batches == 2  # 从 2 号档（4 批）回补 2 批
    assert np.array_equal(res.weights, weights_after(2))


# ---------------------------------------------------------------------------
# 并发：存档 + 调额同时发生，限额始终成立
# ---------------------------------------------------------------------------
def test_concurrent_writes_and_adjustments_hold_limits(tmp_path):
    pool = make_pool(tmp_path, vectors=3, recompute=24)
    errors: list[Exception] = []

    def writer(sid: str) -> None:
        try:
            for no in range(1, 9):
                try:
                    pool.write(
                        session_id=sid,
                        checkpoint_no=no,
                        batches_trained=no * 2,
                        weights=weights_after(no * 2),
                    )
                except PoolLimitError:
                    pass  # 限额竞争下被拒是允许的
        except Exception as exc:  # pragma: no cover - 仅用于暴露并发缺陷
            errors.append(exc)

    def adjuster() -> None:
        try:
            for cap in (2, 3, 1, 3):
                try:
                    pool.adjust_limits(max_weight_vectors=cap)
                except PoolLimitError:
                    pass
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [
        threading.Thread(target=writer, args=(f"s{i}",)) for i in range(4)
    ] + [threading.Thread(target=adjuster) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    status = pool.status()
    assert status["stored_vectors"] <= status["effective_limits"][
        "max_weight_vectors"
    ]
    # 不变量：每个登记条目都必须能在当前两项限额内取回。
    for entry in status["entries"]:
        assert entry["retrieval_recompute_batches"] is not None
        assert (
            entry["retrieval_recompute_batches"]
            <= status["effective_limits"]["max_recompute_batches"]
        )
    # 抽样核对取回权重的确定性正确性。
    for sid in (f"s{i}" for i in range(4)):
        entry = pool.get_entry(sid, 1)
        if entry is not None:
            res = pool.retrieve(sid, 1)
            assert np.array_equal(res.weights, weights_after(2))


def test_concurrent_writes_never_exceed_vector_cap(tmp_path):
    pool = make_pool(tmp_path, vectors=2, recompute=30)
    barrier = threading.Barrier(6)

    def writer(sid: str) -> None:
        barrier.wait()
        try:
            pool.write(
                session_id=sid, checkpoint_no=1, batches_trained=1,
                weights=weights_after(1),
            )
        except PoolLimitError:
            pass

    threads = [threading.Thread(target=writer, args=(f"s{i}",)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # 六个会话各登记一份，但落盘份数绝不超过向量限额。
    assert pool.stored_count() == 2
    assert pool.status()["registered_entries"] == 6
