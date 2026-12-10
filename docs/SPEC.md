# 接口与数据契约规范 (`SPEC.md`)

## 1. 核心数据契约

### 1.1 返程候选记录 (`ReeferSlotRecord`)
- `hub_code: str` — 分拨站编码（如 `WH-HUB-01`）
- `lane_id: str` — 返程干线编码（如 `WH-SH-FRESH`）
- `reefer_id: str` — 冷链车厢编号
- `cargo_id: str` — 待匹配返程货单编号
- `slot_index: int` — 车厢托盘槽位序号
- `dispatch_epoch_s: int` — 计划发车时间戳（秒）
- `telemetry_ts: int` — 传感器遥测采集时间戳（秒）
- `temp_c: float` — 厢内实测温度（摄氏度）
- `target_temp_c: float` — 货品目标温区（摄氏度）
- `load_kg: float` — 可配载净重（公斤）
- `distance_km: float` — 干线运距（公里）
- `base_affinity: float` — 历史车货基础匹配度
- `empty_pallet: bool` — 是否为空托盘占位槽

### 1.2 排序与冷启校准输出
- `RankedBackhaulPair`: 包含 `pair_key`, `reefer_id`, `cargo_id`, `lane_id`, `raw_logit`, `calibrated_score`, `normalized_weight`, `rank_index`。
- `ColdLanePriorState`: 包含 `calibration_version`, `epoch_fence`, `step_count`, `lane_biases`, `lane_counts`, `lane_grad_norms`。
- `CommitOutcome`: 包含 `committed`, `replayed`, `version_id`, `lock_rev`, `shard_id`, `idempotency_key`。

### 1.3 载重/运距离群甄别与隔离输出
- `OutlierPolicy`: 包含 `robust_z_cap`、`hard_reading_ratio`、`min_lane_sample`、`mad_scale_floor`、`hard_absolute_ceiling_kg`、`hard_absolute_ceiling_km`。
- `ChannelEvidence`: 单通道（载重或运距）的 `median`、`mad_scale`、`robust_z`、`hard_ceiling`、`hard_ceiling_breached`，作为系统自定去向的留痕依据。
- `TriageDecision`: 每个有效槽位的 `state`（`CLEARED`/`QUARANTINED`）、`reason_code`、双通道证据、`max_robust_z`、`sample_size` 与 `evidence_digest`（SHA-256）。
- `QuarantineEvent`: 仅追加事件日志条目，含 `seq`、`event_type`（`TRIAGE`/`RELEASE`/`REJECT`）、`from_state`、`to_state`、`reason_code`、`evidence_digest`、`idempotency_key`、`payload_hash`。
- `ReleaseOutcome`: 补证放出/驳回回执，含 `replayed`、`state`、`lock_rev`、`event_seq`。
- `ReconciliationReport`: 隔离台账与发车清单对账结果，含 `blocked_still_dispatched`、`quarantined_undispatched`、`released_undispatched`、`consistent`。

## 2. HTTP API 契约

- `GET /healthz`: 返回服务健康状态、当前生效校准版本及锁版本号。
- `GET /routes`: 返回已注册的 HTTP 端点列表。
- `GET /api/v1/ledger/status`: 返回台账中各版本状态、活跃冷启偏置表及已撤回分片计数。
- `POST /api/v1/sort-rank`: 接收候选列表、截止时间、批大小、`idempotency_key`、`expected_lock_rev` 与 `calibration_version`，执行全链路排序并提交冷启更新；响应包含可发车清单 `dispatch_list` 与 `quarantine` 甄别/对账块。
- `POST /api/v1/coldlane/rollback`: 接收 `target_version_id` 与 `expected_lock_rev`，执行冷启修正版本回滚并返回新快照与锁版本。
- `POST /api/v1/parity/verify`: 对候选数据执行全批、微批与乱序多站分片一致性检验，返回最大绝对误差与名次匹配结果。
- `GET /api/v1/quarantine/status`: 返回隔离台账当前各 `pair_key` 状态、隔离/放出/驳回计数与隔离锁版本号。
- `POST /api/v1/quarantine/release`: 接收 `pair_key`、`idempotency_key`、补证 `evidence`、`expected_lock_rev` 与 `release` 标志，对隔离件执行一次性补证放出或坏读数确认驳回；重复重放返回同一幂等回执。

## 3. 数值与事务不变量

1. **时间窗安全**：所有 `telemetry_ts > cutoff_ts` 的记录必须在入口阶段隔离，严禁进入统计或排序得分。
2. **掩码零贡献**：`slot_mask == 0` 的空托盘与故障探头槽位对计数、方差、归一化分母与梯度总和的贡献恒为 `0.0`。
3. **跨模式等价**：单批、微批与乱序分片归约的得分与先验参数最大绝对差值 `<= 1e-12`。
4. **并发与幂等**：`expected_lock_rev` 不匹配返回 409 冲突并保持台账不变；相同 `idempotency_key` 与载荷哈希重放返回幂等回执。
5. **离群去向可追溯**：每辆被隔离车都必须保留载重与运距双通道稳健统计、原因码与证据摘要；系统只能依据证据决定 `CLEARED`/`QUARANTINED`，不得无依据放行或扣车。
6. **异常件不改写他车名次**：被隔离槽位在矩估计、打分、归一化与冷启梯度累加前剔除；其余车辆的相对名次与无异常基线完全一致，`rank_index` 不被异常件占用或重排。
7. **隔离与冷启双台账解耦**：扣车只写隔离事件台账，不推进冷启先验、不修改冷启先验版本；冷启版本回滚不得清除或改写隔离事件流。
8. **补证一次性**：补证放出/驳回仅允许从 `QUARANTINED` 迁移到 `RELEASED`/`REJECTED` 终态；同一 `idempotency_key` 重放返回原回执且不产生第二条事件，终态后再次补证必须报状态机错误。
9. **回退重放等价完整重放**：隔离状态是仅追加事件日志的归约结果；从事件流重建的状态机、锁版本与在线快照逐键一致，回滚后重放原请求得到相同可发车清单。
10. **资源上限**：甄别与隔离台账保持 O(N) 内存，400 条负载峰值内存与耗时不得超过现网 `bench` 上限（峰值 ≤ 现网峰值，字节/条 ≤ 16384）。
