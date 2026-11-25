"""跨会话共享的检查点池。

值班员可在创建计划时选择把检查点写入共享池，用两项限额控制磁盘占用：

* ``max_weight_vectors``：池内最多保留几份权重向量（落盘的 .npz 份数）；
* ``max_recompute_batches``：每次取档最多允许补算多少批。

被挤出池（不再落盘）的条目不会删除逻辑登记：只要能从“固定初始权重”或
同一会话更早的、仍在池内的权重出发，补算批数不超过
``max_recompute_batches``，原权重就仍可逐元素复现（训练逻辑见
:mod:`app.ml`，每批数据由固定种子独立生成，重跑与首跑完全一致）。

硬约束（对应需求）：

* 调额或存档后，**所有已写档及本次待写档**都必须能在两项限额内取回，
  否则拒绝操作，旧档与生效限额原样保留；
* 池外不另留存档副本：权重文件只存在于池目录；
* 所有公开操作在同一把锁内完成“校验 → 落盘 → 改内存 → 持久化”，
  并发存档与调额同样守得住两项限额；
* 限额与条目登记持久化到 ``state.json``，进程重启后仍可取档并查询
  生效限额。
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass, replace

import numpy as np

from . import ml

STATE_FILENAME = "state.json"
WEIGHTS_SUBDIR = "weights"


class PoolError(Exception):
    """池操作的基础异常。"""


class PoolLimitError(PoolError):
    """操作会突破两项限额之一（映射为 HTTP 409）。"""


class PoolWriteError(PoolError):
    """磁盘写入/持久化失败（映射为 HTTP 500）；内存状态保持不变。"""


@dataclass(frozen=True)
class PoolEntry:
    """一条检查点登记。``stored=False`` 表示权重已被挤出池，仅可补算取回。"""

    session_id: str
    checkpoint_no: int
    batches_trained: int
    stored: bool
    # 写入时的模拟时钟秒，仅用于排查。
    written_at_clock: int = -1
    # 池内单调写入序号，决定挤出顺序（先入先出，最早写入者优先被挤出）。
    write_seq: int = -1

    @property
    def key(self) -> tuple[str, int]:
        return self.session_id, self.checkpoint_no

    def weight_filename(self) -> str:
        return f"{self.session_id}_cp{self.checkpoint_no:03d}.npz"

    def logical_path(self) -> str:
        """池内逻辑路径（不保证文件仍在磁盘上，stored=False 时可被补算）。"""
        return os.path.join(WEIGHTS_SUBDIR, self.weight_filename())


@dataclass(frozen=True)
class RetrieveResult:
    session_id: str
    checkpoint_no: int
    batches_trained: int
    weights: np.ndarray
    # 本次实际补算的批数（直接命中落盘权重为 0）。
    recompute_batches: int
    # initial | stored | checkpoint:<no>
    basis: str


class CheckpointPool:
    """共享检查点池；线程安全，状态持久化在 ``pool_dir`` 下。"""

    def __init__(
        self,
        pool_dir: str,
        max_weight_vectors: int,
        max_recompute_batches: int,
    ) -> None:
        if max_weight_vectors < 0 or max_recompute_batches < 0:
            raise ValueError("池限额必须为非负整数")
        self.pool_dir = pool_dir
        self.weights_dir = os.path.join(pool_dir, WEIGHTS_SUBDIR)
        os.makedirs(self.weights_dir, exist_ok=True)
        self._lock = threading.RLock()
        self._entries: dict[tuple[str, int], PoolEntry] = {}
        self._next_seq = 0
        self._limits = {
            "max_weight_vectors": int(max_weight_vectors),
            "max_recompute_batches": int(max_recompute_batches),
        }
        self._load_state()
        self._reconcile_files()

    # ------------------------------------------------------------------
    # 持久化与启动对账
    # ------------------------------------------------------------------
    @property
    def state_path(self) -> str:
        return os.path.join(self.pool_dir, STATE_FILENAME)

    def _load_state(self) -> None:
        if not os.path.exists(self.state_path):
            self._persist_state_locked()
            return
        try:
            with open(self.state_path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise PoolWriteError(f"池状态文件无法读取: {exc}") from exc
        limits = payload.get("limits", {})
        self._limits = {
            "max_weight_vectors": int(
                limits.get("max_weight_vectors", self._limits["max_weight_vectors"])
            ),
            "max_recompute_batches": int(
                limits.get(
                    "max_recompute_batches", self._limits["max_recompute_batches"]
                )
            ),
        }
        self._entries = {}
        max_seq = -1
        for raw in payload.get("entries", []):
            seq = int(raw.get("write_seq", -1))
            max_seq = max(max_seq, seq)
            entry = PoolEntry(
                session_id=str(raw["session_id"]),
                checkpoint_no=int(raw["checkpoint_no"]),
                batches_trained=int(raw["batches_trained"]),
                stored=bool(raw["stored"]),
                written_at_clock=int(raw.get("written_at_clock", -1)),
                write_seq=seq,
            )
            self._entries[entry.key] = entry
        self._next_seq = max_seq + 1

    def _reconcile_files(self) -> None:
        """启动时以 state.json 为准对账磁盘权重文件。

        登记为落盘但文件缺失/损坏的条目降级为可补算登记；无登记的孤儿
        文件直接清除（写入流程中途失败可能留下孤儿）。
        """
        with self._lock:
            referenced = {e.weight_filename() for e in self._entries.values()}
            try:
                on_disk = set(os.listdir(self.weights_dir))
            except OSError:
                on_disk = set()
            for fname in on_disk - referenced:
                self._safe_remove(os.path.join(self.weights_dir, fname))

            changed = False
            for entry in list(self._entries.values()):
                if not entry.stored:
                    continue
                path = self._weight_path(entry)
                if not os.path.exists(path):
                    self._entries[entry.key] = replace(entry, stored=False)
                    changed = True
                    continue
                try:
                    with np.load(path) as data:
                        batches = int(data["batches_trained"])
                except (OSError, KeyError, ValueError):
                    self._entries[entry.key] = replace(entry, stored=False)
                    changed = True
                    continue
                if batches != entry.batches_trained:
                    # 文件内容与登记不符：不信任该文件，降级并清理。
                    self._safe_remove(path)
                    self._entries[entry.key] = replace(entry, stored=False)
                    changed = True
            if changed:
                self._persist_state_locked()

    def _persist_state_locked(self) -> None:
        payload = {
            "limits": dict(self._limits),
            "entries": [asdict(e) for e in self._entries.values()],
        }
        tmp_path = self.state_path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.state_path)
        except OSError as exc:
            if os.path.exists(tmp_path):
                self._safe_remove(tmp_path)
            raise PoolWriteError(f"池状态持久化失败: {exc}") from exc

    def _weight_path(self, entry: PoolEntry) -> str:
        return os.path.join(self.weights_dir, entry.weight_filename())

    @staticmethod
    def _safe_remove(path: str) -> None:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        except OSError:
            # 清理失败不影响主流程；下次启动对账会再次尝试。
            pass

    # ------------------------------------------------------------------
    # 限额与可取回性
    # ------------------------------------------------------------------
    def effective_limits(self) -> dict:
        with self._lock:
            return dict(self._limits)

    def stored_count(self) -> int:
        with self._lock:
            return sum(1 for e in self._entries.values() if e.stored)

    def list_entries(self) -> list[PoolEntry]:
        with self._lock:
            return sorted(
                self._entries.values(),
                key=lambda e: (e.session_id, e.checkpoint_no),
            )

    def get_entry(self, session_id: str, checkpoint_no: int) -> PoolEntry | None:
        with self._lock:
            return self._entries.get((session_id, checkpoint_no))

    def _recompute_cost_locked(
        self,
        entry: PoolEntry,
        *,
        extra_stored: PoolEntry | None = None,
        removed_keys: set[tuple[str, int]] | None = None,
        max_recompute: int | None = None,
    ) -> int | None:
        """返回取回该条目所需补算批数；超过限额返回 None。

        补算基点只允许：固定初始权重，或同一会话更早、仍落盘的权重。
        """
        removed_keys = removed_keys or set()
        limit = (
            self._limits["max_recompute_batches"]
            if max_recompute is None
            else max_recompute
        )

        def is_stored(key: tuple[str, int]) -> bool:
            if key in removed_keys:
                return False
            if extra_stored is not None and key == extra_stored.key:
                return True
            found = self._entries.get(key)
            return found is not None and found.stored

        if is_stored(entry.key):
            return 0

        best_cost = entry.batches_trained  # 从固定初始权重补算
        for other in self._entries.values():
            if other.session_id != entry.session_id:
                continue
            # 补算只能沿训练方向向前重放：基点必须是同会话、档号更早
            # 且覆盖批次严格更少的落盘权重；否则只能从初始权重补算。
            if other.checkpoint_no >= entry.checkpoint_no:
                continue
            if other.batches_trained >= entry.batches_trained:
                continue
            if not is_stored(other.key):
                continue
            cost = entry.batches_trained - other.batches_trained
            best_cost = min(best_cost, cost)
        return best_cost if best_cost <= limit else None

    def _all_retrievable_locked(
        self,
        *,
        extra_stored: PoolEntry | None,
        removed_keys: set[tuple[str, int]],
        max_recompute: int,
    ) -> bool:
        keys = set(self._entries) | (
            {extra_stored.key} if extra_stored is not None else set()
        )
        for key in keys:
            if extra_stored is not None and key == extra_stored.key:
                entry = extra_stored
            else:
                entry = self._entries[key]
            cost = self._recompute_cost_locked(
                entry,
                extra_stored=extra_stored,
                removed_keys=removed_keys,
                max_recompute=max_recompute,
            )
            if cost is None:
                return False
        return True

    def _plan_evictions_locked(
        self,
        need: int,
        *,
        extra_stored: PoolEntry | None,
        max_recompute: int,
    ) -> list[PoolEntry]:
        """为腾出 ``need`` 个落盘名额挑选被挤出的条目。

        按 (会话号, 档号) 升序逐个尝试（最早写入者优先），每挤出一份都
        要求剩余条目（含待写新档）在补算限额内全部可取回；找不到可行
        挤出对象则说明存档/调额必须被拒绝。
        """
        removed: set[tuple[str, int]] = set()
        evicted: list[PoolEntry] = []
        stored = sorted(
            (e for e in self._entries.values() if e.stored),
            key=lambda e: e.write_seq,
        )
        for _ in range(need):
            chosen: PoolEntry | None = None
            for candidate in stored:
                if candidate.key in removed:
                    continue
                trial = removed | {candidate.key}
                if self._all_retrievable_locked(
                    extra_stored=extra_stored,
                    removed_keys=trial,
                    max_recompute=max_recompute,
                ):
                    chosen = candidate
                    break
            if chosen is None:
                raise PoolLimitError(
                    "无法在保证全部已写档与待写档均可取回的前提下腾出落盘名额"
                )
            removed.add(chosen.key)
            evicted.append(chosen)
        return evicted

    # ------------------------------------------------------------------
    # 存档
    # ------------------------------------------------------------------
    def write(
        self,
        *,
        session_id: str,
        checkpoint_no: int,
        batches_trained: int,
        weights: np.ndarray,
        written_at_clock: int = -1,
    ) -> PoolEntry:
        """写入一份权重向量；必要时按规则挤出旧档。

        任一步失败都不改变既有条目与生效限额。
        """
        if batches_trained < 0 or checkpoint_no <= 0:
            raise PoolError("档号必须为正整数、覆盖批次数必须非负")
        new_entry = PoolEntry(
            session_id=session_id,
            checkpoint_no=checkpoint_no,
            batches_trained=batches_trained,
            stored=True,
            written_at_clock=written_at_clock,
            write_seq=self._next_seq,
        )
        with self._lock:
            if new_entry.key in self._entries:
                raise PoolError(
                    f"检查点 {session_id}#{checkpoint_no} 已存在，禁止覆盖"
                )
            self._next_seq += 1

            vector_cap = self._limits["max_weight_vectors"]
            recompute_cap = self._limits["max_recompute_batches"]
            current_stored = sum(1 for e in self._entries.values() if e.stored)
            overflow = current_stored + 1 - vector_cap
            evicted: list[PoolEntry] = []
            if overflow > 0:
                evicted = self._plan_evictions_locked(
                    overflow,
                    extra_stored=new_entry,
                    max_recompute=recompute_cap,
                )
            removed_keys = {e.key for e in evicted}
            if not self._all_retrievable_locked(
                extra_stored=new_entry,
                removed_keys=removed_keys,
                max_recompute=recompute_cap,
            ):
                raise PoolLimitError(
                    "本次存档后存在无法在补算限额内取回的检查点，存档被拒绝"
                )

            # 先写新权重文件；此刻内存状态尚未改变，失败即无副作用。
            # 注意 np.savez 会自动补 .npz 后缀，临时名必须以 .npz 结尾。
            path = self._weight_path(new_entry)
            tmp_path = f"{path}.tmp.{threading.get_ident()}.npz"
            try:
                np.savez(
                    tmp_path,
                    weights=np.asarray(weights, dtype=np.float64),
                    batches_trained=np.int64(batches_trained),
                    checkpoint_no=np.int64(checkpoint_no),
                    session_id=np.array(session_id),
                )
                os.replace(tmp_path, path)
            except OSError as exc:
                self._safe_remove(tmp_path)
                raise PoolWriteError(f"权重文件写入失败: {exc}") from exc

            # 再改内存并持久化登记；持久化失败回滚内存（新文件成为孤儿，
            # 下次启动对账自动清除），旧档与限额保持不变。
            snapshot = dict(self._entries)
            snapshot_limits = dict(self._limits)
            for old in evicted:
                self._entries[old.key] = replace(old, stored=False)
            self._entries[new_entry.key] = new_entry
            try:
                self._persist_state_locked()
            except PoolWriteError:
                self._entries.clear()
                self._entries.update(snapshot)
                self._limits = snapshot_limits
                raise

            for old in evicted:
                self._safe_remove(self._weight_path(old))
            return new_entry

    # ------------------------------------------------------------------
    # 调额
    # ------------------------------------------------------------------
    def adjust_limits(
        self,
        *,
        max_weight_vectors: int | None = None,
        max_recompute_batches: int | None = None,
    ) -> dict:
        """调整生效限额；不满足“全部条目仍可取回”时拒绝并保留旧限额。"""
        if max_weight_vectors is not None and max_weight_vectors < 0:
            raise PoolError("max_weight_vectors 必须为非负整数")
        if max_recompute_batches is not None and max_recompute_batches < 0:
            raise PoolError("max_recompute_batches 必须为非负整数")
        with self._lock:
            new_limits = dict(self._limits)
            if max_weight_vectors is not None:
                new_limits["max_weight_vectors"] = int(max_weight_vectors)
            if max_recompute_batches is not None:
                new_limits["max_recompute_batches"] = int(max_recompute_batches)
            if new_limits == self._limits:
                return dict(self._limits)

            stored = sorted(
                (e for e in self._entries.values() if e.stored),
                key=lambda e: e.write_seq,
            )
            overflow = len(stored) - new_limits["max_weight_vectors"]
            evicted: list[PoolEntry] = []
            removed: set[tuple[str, int]] = set()
            if overflow > 0:
                # 调额场景没有“待写新档”，extra_stored=None。
                for _ in range(overflow):
                    chosen: PoolEntry | None = None
                    for candidate in stored:
                        if candidate.key in removed:
                            continue
                        trial = removed | {candidate.key}
                        if self._all_retrievable_locked(
                            extra_stored=None,
                            removed_keys=trial,
                            max_recompute=new_limits["max_recompute_batches"],
                        ):
                            chosen = candidate
                            break
                    if chosen is None:
                        raise PoolLimitError(
                            "降额后存在无法在新补算限额内取回的检查点，调额被拒绝"
                        )
                    removed.add(chosen.key)
                    evicted.append(chosen)

            if not self._all_retrievable_locked(
                extra_stored=None,
                removed_keys=removed,
                max_recompute=new_limits["max_recompute_batches"],
            ):
                raise PoolLimitError(
                    "新补算限额无法覆盖全部已写档的取回成本，调额被拒绝"
                )

            snapshot_entries = dict(self._entries)
            snapshot_limits = dict(self._limits)
            for old in evicted:
                self._entries[old.key] = replace(old, stored=False)
            self._limits = new_limits
            try:
                self._persist_state_locked()
            except PoolWriteError:
                self._entries.clear()
                self._entries.update(snapshot_entries)
                self._limits = snapshot_limits
                raise
            for old in evicted:
                self._safe_remove(self._weight_path(old))
            return dict(self._limits)

    # ------------------------------------------------------------------
    # 取档
    # ------------------------------------------------------------------
    def retrieve(self, session_id: str, checkpoint_no: int) -> RetrieveResult:
        """凭会话号与档号取回原权重，返回实际补算批数与补算基点。"""
        with self._lock:
            entry = self._entries.get((session_id, checkpoint_no))
            if entry is None:
                raise PoolError(
                    f"池内不存在会话 {session_id} 的 {checkpoint_no} 号检查点"
                )
            cost = self._recompute_cost_locked(entry)
            if cost is None:
                raise PoolLimitError(
                    f"取回该检查点需要的补算批数超过限额 "
                    f"{self._limits['max_recompute_batches']}"
                )

            if entry.stored:
                weights = self._load_weights(entry)
                basis = "stored"
                recompute = 0
            else:
                base_entry = self._best_stored_base_locked(entry)
                if base_entry is not None:
                    weights = self._load_weights(base_entry)
                    start_batch = base_entry.batches_trained
                    basis = f"checkpoint:{base_entry.checkpoint_no}"
                else:
                    weights = ml.initial_weights()
                    start_batch = 0
                    basis = "initial"
                for batch_index in range(start_batch, entry.batches_trained):
                    weights = ml.train_one_batch(weights, batch_index)
                recompute = entry.batches_trained - start_batch

            # 确定性不变量：补算结果必须等于“从初始权重不间断训练到该进度”
            # 的参考权重，逐元素一致。
            expected = ml.reference_uninterrupted(entry.batches_trained)
            if not np.array_equal(weights, expected):
                raise PoolError("补算权重与确定性参考不一致（数据或文件损坏）")
            return RetrieveResult(
                session_id=entry.session_id,
                checkpoint_no=entry.checkpoint_no,
                batches_trained=entry.batches_trained,
                weights=weights.copy(),
                recompute_batches=recompute,
                basis=basis,
            )

    def _best_stored_base_locked(self, entry: PoolEntry) -> PoolEntry | None:
        """同会话更早、仍落盘且覆盖批次严格更少的权重中，覆盖批次最多者。"""
        best: PoolEntry | None = None
        for other in self._entries.values():
            if other.session_id != entry.session_id:
                continue
            if other.checkpoint_no >= entry.checkpoint_no:
                continue
            if other.batches_trained >= entry.batches_trained:
                continue
            if not other.stored:
                continue
            if best is None or other.batches_trained > best.batches_trained:
                best = other
        return best

    def _load_weights(self, entry: PoolEntry) -> np.ndarray:
        path = self._weight_path(entry)
        try:
            with np.load(path) as data:
                weights = data["weights"].copy()
                batches = int(data["batches_trained"])
        except OSError as exc:
            raise PoolWriteError(f"权重文件无法读取: {exc}") from exc
        if batches != entry.batches_trained:
            raise PoolError("权重文件内容与池登记不一致")
        return weights

    # ------------------------------------------------------------------
    # 状态视图
    # ------------------------------------------------------------------
    def status(self) -> dict:
        with self._lock:
            entries = []
            for entry in sorted(
                self._entries.values(),
                key=lambda e: (e.session_id, e.checkpoint_no),
            ):
                cost = self._recompute_cost_locked(entry)
                entries.append(
                    {
                        "session_id": entry.session_id,
                        "checkpoint_no": entry.checkpoint_no,
                        "batches_trained": entry.batches_trained,
                        "stored": entry.stored,
                        "weight_file": entry.logical_path() if entry.stored else None,
                        "retrieval_recompute_batches": cost,
                        "written_at_clock": entry.written_at_clock,
                    }
                )
            return {
                "effective_limits": dict(self._limits),
                "stored_vectors": sum(1 for e in self._entries.values() if e.stored),
                "registered_entries": len(self._entries),
                "pool_dir": self.pool_dir,
                "entries": entries,
            }
