"""FastAPI 入口：本地单卡夜班训练 + 定时评测演练。

端点：
* ``POST /plans``          提交排程请求；有解才创建演练会话，无解不启动；
                           ``use_shared_pool=true`` 时检查点写入共享池
* ``GET  /sessions``       列出会话
* ``GET  /sessions/{id}``  查询模拟时钟与已执行时段
* ``POST /sessions/{id}/advance``  推进模拟时钟，重放训练/存档/评测
* ``GET  /sessions/{id}/results``  最终权重与不间断训练一致性结论
* ``GET  /pool``           共享池：生效限额、实存份数与全部条目
* ``PUT  /pool/limits``    值班员调整池两项限额（守不住限额则拒绝）
* ``GET  /sessions/{id}/checkpoints/{no}``  凭会话号与档号取回原权重
* ``GET  /docs``           Swagger UI（自动生成）
"""

from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException

from .pool import CheckpointPool, PoolError, PoolLimitError, PoolWriteError
from .schemas import PlanRequest, PoolLimitsRequest
from .scheduler import EvaluationSpec, solve
from .simulator import Session

DATA_DIR = os.environ.get("APP_DATA_DIR", os.path.join(os.getcwd(), "sessions_data"))
os.makedirs(DATA_DIR, exist_ok=True)

# 共享池目录与默认限额，可用环境变量覆盖。
POOL_DIR = os.path.join(DATA_DIR, "shared_pool")
DEFAULT_MAX_WEIGHT_VECTORS = int(os.environ.get("APP_POOL_MAX_VECTORS", "4"))
DEFAULT_MAX_RECOMPUTE_BATCHES = int(os.environ.get("APP_POOL_MAX_RECOMPUTE", "8"))

SESSIONS: dict[str, Session] = {}
POOL = CheckpointPool(
    pool_dir=POOL_DIR,
    max_weight_vectors=DEFAULT_MAX_WEIGHT_VECTORS,
    max_recompute_batches=DEFAULT_MAX_RECOMPUTE_BATCHES,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    # 内存会话随进程结束；池条目、限额与权重文件保留在 POOL_DIR，
    # 重启后仍可凭会话号+档号取档，并查询生效限额。


app = FastAPI(
    title="单卡夜班训练与定时评测演练",
    version="1.1.0",
    description=(
        "提交至多 24 批训练耗时、至多 4 场互不重叠评测及检查点/重跑预算，"
        "求解器在满足全部独占与续训约束时受理并启动确定性模拟；"
        "推进模拟时钟可查实跑时段、重跑批数与推理结果，最终权重与"
        "不间断训练逐元素一致。可选共享检查点池：限额内挤出旧档后，"
        "仍可凭会话号与档号通过逐批补算取回原定档。"
    ),
    lifespan=lifespan,
)


@app.post("/plans", status_code=201)
def create_plan(req: PlanRequest) -> dict:
    specs = [
        EvaluationSpec(
            eval_id=e.eval_id,
            start=e.start,
            end=e.end,
            min_checkpoint_batches=e.min_checkpoint_batches,
        )
        for e in req.evaluations
    ]
    result = solve(
        durations=list(req.durations),
        evaluations=specs,
        max_checkpoints=req.max_checkpoints,
        max_rerun_batches=req.max_rerun_batches,
    )
    if not result.feasible:
        # 无解不启动：不创建任何会话/目录，返回 422 说明原因。
        raise HTTPException(
            status_code=422,
            detail={
                "accepted": False,
                "message": "无满足限制的排法，演练未启动",
                "reasons": result.reasons,
            },
        )

    session_id = uuid.uuid4().hex[:12]
    session = Session(
        session_id=session_id,
        plan=result,
        data_dir=DATA_DIR,
        num_batches=len(req.durations),
        pool=POOL if req.use_shared_pool else None,
    )
    SESSIONS[session_id] = session
    return {
        "accepted": True,
        "session_id": session_id,
        "use_shared_pool": req.use_shared_pool,
        "checkpoints_used": result.checkpoints_used,
        "reruns_total": result.reruns_total,
        "makespan": result.makespan,
        "segments": [s.as_dict() for s in result.segments],
    }


@app.get("/sessions")
def list_sessions() -> dict:
    return {
        "sessions": [
            {"session_id": sid, **{k: v for k, v in s.status().items()
                                   if k != "session_id"}}
            for sid, s in sorted(SESSIONS.items())
        ]
    }


@app.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    session = _require_session(session_id)
    return session.status()


@app.post("/sessions/{session_id}/advance")
def advance_clock(session_id: str, seconds: int) -> dict:
    session = _require_session(session_id)
    if seconds <= 0:
        raise HTTPException(status_code=400, detail="seconds 必须为正整数")
    try:
        return session.advance(seconds)
    except PoolLimitError as exc:
        # 存档/取档突破两项限额：时段未完成，旧档与生效限额保持不变。
        raise HTTPException(
            status_code=409,
            detail={"error": "pool_limit_violation", "message": str(exc)},
        )
    except PoolWriteError as exc:
        # 写入失败：不产生部分效果，失败的存档时段不记为完成。
        raise HTTPException(
            status_code=500,
            detail={"error": "pool_write_failed", "message": str(exc)},
        )


@app.get("/sessions/{session_id}/results")
def get_results(session_id: str) -> dict:
    session = _require_session(session_id)
    out = session.results()
    out["session_id"] = session_id
    return out


@app.get("/sessions/{session_id}/checkpoints/{checkpoint_no}")
def retrieve_checkpoint(session_id: str, checkpoint_no: int) -> dict:
    """凭会话号与档号从共享池取回原权重，返回实际补算批数。"""
    if checkpoint_no <= 0:
        raise HTTPException(status_code=400, detail="档号必须为正整数")
    try:
        result = POOL.retrieve(session_id, checkpoint_no)
    except PoolLimitError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error": "pool_limit_violation", "message": str(exc)},
        )
    except PoolError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {
        "session_id": result.session_id,
        "checkpoint_no": result.checkpoint_no,
        "batches_trained": result.batches_trained,
        "weights": [float(v) for v in result.weights],
        "recompute_batches": result.recompute_batches,
        "recompute_basis": result.basis,
    }


@app.get("/pool")
def pool_status() -> dict:
    """查看生效限额、实存权重向量份数与全部登记条目。"""
    return POOL.status()


@app.put("/pool/limits")
def adjust_pool_limits(req: PoolLimitsRequest) -> dict:
    """调整共享池两项限额；守不住“全部条目仍可取回”则拒绝并保留旧限额。"""
    try:
        limits = POOL.adjust_limits(
            max_weight_vectors=req.max_weight_vectors,
            max_recompute_batches=req.max_recompute_batches,
        )
    except PoolLimitError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "pool_limit_violation",
                "message": str(exc),
                "effective_limits": POOL.effective_limits(),
            },
        )
    except PoolWriteError as exc:
        raise HTTPException(
            status_code=500,
            detail={"error": "pool_write_failed", "message": str(exc)},
        )
    return {
        "effective_limits": limits,
        "stored_vectors": POOL.stored_count(),
        "entries": POOL.status()["entries"],
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "numpy": np.__version__,
        "pool_limits": POOL.effective_limits(),
    }


def _require_session(session_id: str) -> Session:
    if session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="会话不存在或未受理")
    return SESSIONS[session_id]
