#!/usr/bin/env python3
"""共享检查点池演练（纯标准库）：降额后取档与评测的端到端演示。

流程：
1. 建 3 个池模式会话，各写 1 份检查点（池内实存 3 份权重向量）；
2. 查看生效限额与实存份数；
3. 把“最多存几份权重向量”从 3 降到 1，观察旧档被挤出但仍登记可取；
4. 凭会话号 + 档号取回被挤出的原定档，核对实际补算批数与权重正确性；
5. 演示守不住两项限额的调额/存档如何被拒绝，且旧档与限额保留；
6. 新建会话，在评测前把其检查点挤出，观察评测返回实际补算批数，
   且补算不占模拟时钟、不增重跑预算，最终权重仍与不间断训练一致。

用法：
    python demo/run_pool_demo.py
    BASE_URL=http://host:port python demo/run_pool_demo.py
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000")


def call(method: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        BASE_URL + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def run_to_finish(sid: str) -> None:
    for _ in range(500):
        status, body = call("POST", f"/sessions/{sid}/advance?seconds=2")
        assert status == 200, body
        if body["finished"]:
            return
    raise AssertionError(f"会话 {sid} 未在限定推进次数内完成")


def single_eval_plan(start: int) -> dict:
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


def show_pool(title: str) -> dict:
    status, body = call("GET", "/pool")
    assert status == 200, body
    print(f"==> {title}")
    print(
        f"    生效限额: 最多 {body['effective_limits']['max_weight_vectors']} 份"
        f"权重向量，每次取档最多补算 "
        f"{body['effective_limits']['max_recompute_batches']} 批；"
        f"实存 {body['stored_vectors']} 份，登记 {body['registered_entries']} 条"
    )
    for e in body["entries"]:
        flag = "落盘" if e["stored"] else "已挤出"
        print(
            f"      - 会话 {e['session_id']} 档{e['checkpoint_no']}"
            f"（覆盖 {e['batches_trained']} 批，{flag}，"
            f"取回需补算 {e['retrieval_recompute_batches']} 批）"
        )
    return body


def main() -> int:
    print(f"==> 对接服务 {BASE_URL}")

    # 1. 三个池模式会话，各落一份检查点。
    sids: list[str] = []
    for i in range(3):
        status, body = call("POST", "/plans", single_eval_plan(10 + i * 20))
        assert status == 201, body
        sid = body["session_id"]
        sids.append(sid)
        run_to_finish(sid)
        print(f"    会话 {sid} 完成，检查点已写入共享池")

    # 2. 查看限额与实存份数。
    show_pool("初始池状态")

    # 3. 降额：3 份 -> 1 份。
    status, body = call("PUT", "/pool/limits", {"max_weight_vectors": 1})
    assert status == 200, body
    pool = show_pool("降额到最多 1 份权重向量后（旧档被挤出但仍登记）")
    assert pool["stored_vectors"] == 1

    # 4. 取回被挤出的最早档，核对补算批数与权重。
    evicted_sid = sids[0]
    status, got = call("GET", f"/sessions/{evicted_sid}/checkpoints/1")
    assert status == 200, got
    print(
        f"==> 取回会话 {evicted_sid} 的 1 号档："
        f"基点={got['recompute_basis']}，实际补算 {got['recompute_batches']} 批，"
        f"权重 {len(got['weights'])} 维"
    )
    assert got["recompute_batches"] > 0

    # 5. 守不住限额的调额被拒绝，旧档与生效限额保留。
    before = call("GET", "/pool")[1]
    status, rejected = call(
        "PUT",
        "/pool/limits",
        {"max_weight_vectors": 1, "max_recompute_batches": 0},
    )
    assert status == 409, rejected
    print(f"==> 拒绝破坏性调额（409）：{rejected['detail']['message']}")
    after = call("GET", "/pool")[1]
    assert after["effective_limits"] == before["effective_limits"]
    assert after["stored_vectors"] == before["stored_vectors"]
    print("    旧档与生效限额原样保留 ✓")

    # 6. 评测命中已挤出档：新会话写完检查点后、评测前把向量名额清零，
    # 强制评测对原定档走补算（补算限额仍给足，保证可取回）。
    call("PUT", "/pool/limits",
         {"max_weight_vectors": 2, "max_recompute_batches": 12})
    plan = {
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
    status, body = call("POST", "/plans", plan)
    assert status == 201, body
    sid2 = body["session_id"]
    reruns_planned = body["reruns_total"]

    # 推进到第一个检查点写完（评测窗口 10..12 之前，存档段 8..10）。
    call("POST", f"/sessions/{sid2}/advance?seconds=10")
    mine = next(
        e for e in call("GET", "/pool")[1]["entries"]
        if e["session_id"] == sid2 and e["checkpoint_no"] == 1
    )
    assert mine["stored"] is True
    # 向量名额清零：该会话刚写的检查点被挤出。
    call("PUT", "/pool/limits", {"max_weight_vectors": 0})
    mine = next(
        e for e in call("GET", "/pool")[1]["entries"]
        if e["session_id"] == sid2 and e["checkpoint_no"] == 1
    )
    assert mine["stored"] is False
    print(f"==> 会话 {sid2} 的检查点已在评测前被挤出，继续推进模拟时钟")
    # 恢复名额，保证后续检查点可以正常写入。
    call("PUT", "/pool/limits", {"max_weight_vectors": 2})
    run_to_finish(sid2)
    session = call("GET", f"/sessions/{sid2}")[1]
    eval_events = [
        e for e in session["executed_segments"] if e["kind"] == "evaluation"
    ]
    for ev in eval_events:
        inf = ev["inference"]
        print(
            f"    评测 {ev['eval_id']}：取档实际补算 "
            f"{inf['recompute_batches']} 批（基点 {inf['recompute_basis']}），"
            f"MSE={inf['mse']:.6f}"
        )
    assert any(ev["inference"]["recompute_batches"] > 0 for ev in eval_events)

    results = call("GET", f"/sessions/{sid2}/results")[1]
    assert results["consistent_with_uninterrupted"] is True
    # 补算不占模拟时钟：结束时钟等于排程 makespan；且不增重跑预算。
    assert session["clock"] == body["makespan"]
    assert session["reruns_executed"] == reruns_planned
    print(
        f"==> 评测与随后续训使用同一份原定档；重跑 {session['reruns_executed']}"
        f" 批（= 计划 {reruns_planned} 批，补算未占预算）；"
        f"最终权重与不间断训练逐元素一致 ✓"
    )

    show_pool("最终池状态")
    print("==> 共享检查点池演练全部通过 ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
