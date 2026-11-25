"""共享检查点池的 FastAPI 端到端测试。

覆盖：池模式演练全流程、降额后取档与评测补算、调额/存档被拒时旧档
与限额保留、重启后仍可取档并查生效限额，以及并发存档守限额。
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import ml
from app.main import app, SESSIONS
from app.pool import CheckpointPool
from app.simulator import Session


@pytest.fixture(autouse=True)
def _reset_global_pool(tmp_path, monkeypatch):
    """每个用例使用独立的池目录与内存会话，避免相互污染。"""
    SESSIONS.clear()
    data_dir = tmp_path / "data"
    pool = CheckpointPool(
        pool_dir=str(data_dir / "shared_pool"),
        max_weight_vectors=3,
        max_recompute_batches=12,
    )
    monkeypatch.setattr("app.main.POOL", pool)
    monkeypatch.setattr("app.main.DATA_DIR", str(data_dir))
    yield pool
    SESSIONS.clear()


client = TestClient(app)


def _run_to_finish(sid: str) -> None:
    for _ in range(500):
        out = client.post(f"/sessions/{sid}/advance?seconds=1").json()
        if out["finished"]:
            return
    raise AssertionError("会话未能在限定推进次数内完成")


def _plan_payload(**overrides) -> dict:
    payload = {
        "durations": [3] * 8,
        "evaluations": [
            {"eval_id": 1, "start": 12, "end": 14,
             "min_checkpoint_batches": 2},
            {"eval_id": 2, "start": 30, "end": 32,
             "min_checkpoint_batches": 3},
        ],
        "max_checkpoints": 2,
        "max_rerun_batches": 20,
        "use_shared_pool": True,
    }
    payload.update(overrides)
    return payload


def test_pool_plan_lifecycle_and_no_outside_copy(tmp_path, _reset_global_pool):
    r = client.post("/plans", json=_plan_payload())
    assert r.status_code == 201
    body = r.json()
    assert body["use_shared_pool"] is True
    sid = body["session_id"]
    _run_to_finish(sid)

    status = client.get(f"/sessions/{sid}").json()
    assert status["shared_pool"] is True
    cp_events = [e for e in status["executed_segments"]
                 if e["kind"] == "checkpoint"]
    # 池模式路径是池内逻辑路径，会话目录下不应出现权重副本。
    for ev in cp_events:
        assert ev["checkpoint_path"].startswith("weights/")
    # 结果仍与不间断训练逐元素一致。
    results = client.get(f"/sessions/{sid}/results").json()
    assert results["consistent_with_uninterrupted"] is True
    assert results["max_abs_diff"] == 0.0

    # 池外不另留存档副本：不存在以会话号命名的独立检查点目录，
    # 所有权重文件都在池的 weights/ 子目录内。
    session_dir = tmp_path / "data" / sid
    assert not session_dir.exists()
    weight_files = list((tmp_path / "data" / "shared_pool" / "weights").iterdir())
    assert weight_files and all(f.name.startswith(sid) for f in weight_files)


def test_pool_status_reports_limits_and_stored_count(_reset_global_pool):
    status = client.get("/pool").json()
    assert status["effective_limits"] == {
        "max_weight_vectors": 3,
        "max_recompute_batches": 12,
    }
    assert status["stored_vectors"] == 0
    assert status["entries"] == []

    client.post("/plans", json=_plan_payload(max_checkpoints=1))
    sid = next(iter(SESSIONS))
    _run_to_finish(sid)
    status = client.get("/pool").json()
    assert status["stored_vectors"] == 1
    assert status["registered_entries"] == 1
    entry = status["entries"][0]
    assert entry["session_id"] == sid
    assert entry["stored"] is True
    assert entry["retrieval_recompute_batches"] == 0


def test_retrieve_endpoint_returns_recompute_batches(_reset_global_pool):
    client.post("/plans", json=_plan_payload(max_checkpoints=2))
    sid = next(iter(SESSIONS))
    _run_to_finish(sid)

    # 直接命中落盘档：补算 0。
    r = client.get(f"/sessions/{sid}/checkpoints/1")
    assert r.status_code == 200
    body = r.json()
    assert body["recompute_batches"] == 0
    assert body["recompute_basis"] == "stored"
    assert np.allclose(body["weights"], ml.reference_uninterrupted(
        body["batches_trained"]
    ))

    # 不存在的档号/会话。
    assert client.get(f"/sessions/{sid}/checkpoints/99").status_code == 404
    assert client.get("/sessions/ghost/checkpoints/1").status_code == 404


def _single_eval_plan(sid_index: int) -> dict:
    # 每场单评测计划写 1 个检查点；三个会话 => 池里三份不同覆盖度的权重。
    start = 10 + sid_index * 20
    return {
        "durations": [2] * 8,
        "evaluations": [
            {"eval_id": 1, "start": start, "end": start + 2,
             "min_checkpoint_batches": 1},
        ],
        "max_checkpoints": 1,
        "max_rerun_batches": 30,
        "use_shared_pool": True,
    }


def test_reduce_vector_limit_then_retrieve_and_evaluate_with_recompute(
    _reset_global_pool,
):
    """降额演练：挤出旧档后，取档与评测都走补算，并返回实际补算批数。"""
    sids = []
    for i in range(3):
        r = client.post("/plans", json=_single_eval_plan(i))
        assert r.status_code == 201
        sid = r.json()["session_id"]
        sids.append(sid)
        _run_to_finish(sid)

    pool_status = client.get("/pool").json()
    assert pool_status["stored_vectors"] == 3
    assert pool_status["registered_entries"] == 3

    # 降额到 1 份向量：最早两份被挤出，但在补算限额 12 内仍可取回。
    r = client.put("/pool/limits", json={"max_weight_vectors": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["effective_limits"]["max_weight_vectors"] == 1
    assert body["stored_vectors"] == 1

    # 取被挤出的最早档：补算批数 > 0，权重与参考权重逐元素一致。
    evicted_sid = sids[0]
    r = client.get(f"/sessions/{evicted_sid}/checkpoints/1")
    assert r.status_code == 200
    got = r.json()
    assert got["recompute_batches"] > 0
    assert got["recompute_basis"] == "initial"
    assert np.allclose(
        got["weights"], ml.reference_uninterrupted(got["batches_trained"])
    )

    # 评测也返回实际补算批数：新会话写完检查点后、评测开始前，把向量
    # 限额降到 0，强制评测时对原定档走补算（补算限额放宽到 12 保证可取）。
    client.put("/pool/limits", json={
        "max_weight_vectors": 2, "max_recompute_batches": 12,
    })
    early_plan = {
        "durations": [2] * 8,
        "evaluations": [
            {"eval_id": 1, "start": 10, "end": 12,
             "min_checkpoint_batches": 1},
            {"eval_id": 2, "start": 22, "end": 24,
             "min_checkpoint_batches": 2},
        ],
        "max_checkpoints": 2,
        "max_rerun_batches": 30,
        "use_shared_pool": True,
    }
    r = client.post("/plans", json=early_plan)
    sid2 = r.json()["session_id"]
    session = SESSIONS[sid2]
    first_cp_end = next(
        s.end for s in session.plan.segments if s.kind == "checkpoint"
    )
    # 推进到检查点写完、评测尚未开始。
    client.post(f"/sessions/{sid2}/advance?seconds={first_cp_end}")
    entry = next(
        e for e in client.get("/pool").json()["entries"]
        if e["session_id"] == sid2 and e["checkpoint_no"] == 1
    )
    assert entry["stored"] is True
    # 向量名额清零：全部落盘档被挤出，但补算限额 12 保证仍可取回。
    cap_resp = client.put(
        "/pool/limits", json={"max_weight_vectors": 0}
    )
    assert cap_resp.status_code == 200, cap_resp.json()
    entry = next(
        e for e in client.get("/pool").json()["entries"]
        if e["session_id"] == sid2 and e["checkpoint_no"] == 1
    )
    assert entry["stored"] is False

    # 继续推进前恢复向量名额，避免第二份检查点写入被拒。
    client.put("/pool/limits", json={"max_weight_vectors": 2})

    # 继续推进：评测取档必须补算，并把实际补算批数带在推理结果里；
    # 补算不占模拟时钟，排程总时长不变，最终权重仍与不间断训练一致。
    _run_to_finish(sid2)
    status = client.get(f"/sessions/{sid2}").json()
    eval_events = [e for e in status["executed_segments"]
                   if e["kind"] == "evaluation"]
    assert eval_events and all(
        "recompute_batches" in ev["inference"] for ev in eval_events
    )
    assert any(ev["inference"]["recompute_batches"] > 0 for ev in eval_events)
    results = client.get(f"/sessions/{sid2}/results").json()
    assert results["consistent_with_uninterrupted"] is True
    # 补算不占重跑预算：重跑批数只由排程计划决定。
    assert status["reruns_executed"] == r.json()["reruns_total"]


def test_recompute_does_not_touch_clock_or_rerun_budget(_reset_global_pool):
    client.post("/plans", json=_plan_payload(max_checkpoints=2))
    sid = next(iter(SESSIONS))
    _run_to_finish(sid)
    before = client.get(f"/sessions/{sid}").json()
    client.put("/pool/limits", json={"max_weight_vectors": 1})
    # 多次取档（含补算）不改变模拟时钟、重跑计数。
    for no in (1, 2):
        client.get(f"/sessions/{sid}/checkpoints/{no}")
    after = client.get(f"/sessions/{sid}").json()
    assert after["clock"] == before["clock"]
    assert after["reruns_executed"] == before["reruns_executed"]


def test_adjustment_rejected_keeps_old_limits_and_entries(_reset_global_pool):
    # 三个会话各写一份检查点（覆盖 4 批），池内实存 3 份。
    sids = []
    for i in range(3):
        client.post("/plans", json=_single_eval_plan(i))
        sid = list(SESSIONS)[-1]
        sids.append(sid)
        _run_to_finish(sid)
    before = client.get("/pool").json()
    assert before["stored_vectors"] == 3

    # 降到 1 份向量且补算限额 0：被挤出的两份无法补算取回 => 拒绝。
    r = client.put("/pool/limits", json={
        "max_weight_vectors": 1, "max_recompute_batches": 0,
    })
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert detail["error"] == "pool_limit_violation"
    # 生效限额与旧档原样保留。
    after = client.get("/pool").json()
    assert after["effective_limits"] == before["effective_limits"]
    assert after["stored_vectors"] == before["stored_vectors"]
    # 被拒后取档仍全部直接命中，无需补算。
    for sid in sids:
        got = client.get(f"/sessions/{sid}/checkpoints/1").json()
        assert got["recompute_batches"] == 0

    # 同样的向量降额在给足补算限额时应成功。
    r = client.put("/pool/limits", json={"max_weight_vectors": 1})
    assert r.status_code == 200
    assert r.json()["stored_vectors"] == 1

    # 请求体至少需要一项限额。
    r = client.put("/pool/limits", json={})
    assert r.status_code == 422
    r = client.put("/pool/limits", json={"max_weight_vectors": -1})
    assert r.status_code == 422


def test_failed_checkpoint_segment_not_marked_complete(_reset_global_pool, monkeypatch):
    client.post("/plans", json=_plan_payload(max_checkpoints=1))
    sid = next(iter(SESSIONS))
    session: Session = SESSIONS[sid]

    calls = {"n": 0}
    real_write = type(session.pool).write

    def flaky_write(self, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            from app.pool import PoolWriteError
            raise PoolWriteError("模拟磁盘故障")
        return real_write(self, **kwargs)

    monkeypatch.setattr(type(session.pool), "write", flaky_write)

    # 推进到第一个检查点时段完成时刻（排程中首批存档在评测前）。
    plan = session.plan
    first_cp = next(s for s in plan.segments if s.kind == "checkpoint")
    r = client.post(
        f"/sessions/{sid}/advance?seconds={first_cp.end}"
    )
    assert r.status_code == 500
    # 失败的存档时段不记为完成：时钟与游标停在存档之前。
    status = client.get(f"/sessions/{sid}").json()
    assert all(e["kind"] != "checkpoint"
               for e in status["executed_segments"])
    assert status["checkpoints_written"] == 0

    # 故障恢复后重试，同一时段可以正常完成。
    monkeypatch.undo()
    out = client.post(
        f"/sessions/{sid}/advance?seconds={first_cp.end}"
    ).json()
    assert any(e["kind"] == "checkpoint" for e in out["advanced_events"])
    _run_to_finish(sid)
    results = client.get(f"/sessions/{sid}/results").json()
    assert results["consistent_with_uninterrupted"] is True


def test_pool_state_survives_restart(tmp_path, _reset_global_pool):
    client.post("/plans", json=_plan_payload(max_checkpoints=3))
    sid = next(iter(SESSIONS))
    _run_to_finish(sid)
    client.put("/pool/limits", json={
        "max_weight_vectors": 2, "max_recompute_batches": 9,
    })
    pool_dir = tmp_path / "data" / "shared_pool"

    # 模拟进程重启：用同一目录新建池，构造默认限额应被 state.json 覆盖。
    reborn = CheckpointPool(
        pool_dir=str(pool_dir),
        max_weight_vectors=99,
        max_recompute_batches=99,
    )
    assert reborn.effective_limits() == {
        "max_weight_vectors": 2,
        "max_recompute_batches": 9,
    }
    # 重启后凭会话号与档号仍可取档（含被挤出档的补算）。
    res = reborn.retrieve(sid, 1)
    assert np.allclose(
        res.weights, ml.reference_uninterrupted(res.batches_trained)
    )

    # 通过 HTTP 视图再核一次：把重启后的池挂回应用。
    import app.main as main_mod
    main_mod.POOL = reborn
    status = client.get("/pool").json()
    assert status["effective_limits"]["max_weight_vectors"] == 2
    r = client.get(f"/sessions/{sid}/checkpoints/1")
    assert r.status_code == 200


def test_concurrent_pool_sessions_hold_limits(_reset_global_pool):
    import threading

    payload = _plan_payload(max_checkpoints=4)
    sids = []
    for _ in range(4):
        r = client.post("/plans", json=payload)
        sids.append(r.json()["session_id"])

    errors = []

    def driver(sid: str) -> None:
        try:
            for _ in range(300):
                out = client.post(
                    f"/sessions/{sid}/advance?seconds=2"
                ).json()
                if out.get("finished"):
                    break
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def adjuster() -> None:
        try:
            for cap in (3, 4, 2, 4, 1):
                client.put("/pool/limits", json={"max_weight_vectors": cap})
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=driver, args=(s,)) for s in sids]
    threads.append(threading.Thread(target=adjuster))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    status = client.get("/pool").json()
    assert status["stored_vectors"] <= status["effective_limits"][
        "max_weight_vectors"
    ]
    for entry in status["entries"]:
        assert entry["retrieval_recompute_batches"] <= status[
            "effective_limits"
        ]["max_recompute_batches"]


def test_non_pool_plan_keeps_legacy_behavior(tmp_path, _reset_global_pool):
    r = client.post("/plans", json=_plan_payload(use_shared_pool=False))
    assert r.status_code == 201
    assert r.json()["use_shared_pool"] is False
    sid = r.json()["session_id"]
    _run_to_finish(sid)
    # 非池模式不在共享池登记。
    assert client.get("/pool").json()["registered_entries"] == 0
    status = client.get(f"/sessions/{sid}").json()
    assert status["shared_pool"] is False
    # 旧的会话目录落盘方式仍然可用。
    assert (tmp_path / "data" / sid).is_dir()
    results = client.get(f"/sessions/{sid}/results").json()
    assert results["consistent_with_uninterrupted"] is True
