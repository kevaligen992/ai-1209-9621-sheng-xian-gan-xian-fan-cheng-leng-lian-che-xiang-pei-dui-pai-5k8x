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

## 2. HTTP API 契约

- `GET /healthz`: 返回服务健康状态、当前生效校准版本及锁版本号。
- `GET /routes`: 返回已注册的 HTTP 端点列表。
- `GET /api/v1/ledger/status`: 返回台账中各版本状态、活跃冷启偏置表及已撤回分片计数。
- `POST /api/v1/sort-rank`: 接收候选列表、截止时间、批大小、`idempotency_key`、`expected_lock_rev` 与 `calibration_version`，执行全链路排序并提交冷启更新。
- `POST /api/v1/coldlane/rollback`: 接收 `target_version_id` 与 `expected_lock_rev`，执行冷启修正版本回滚并返回新快照与锁版本。
- `POST /api/v1/parity/verify`: 对候选数据执行全批、微批与乱序多站分片一致性检验，返回最大绝对误差与名次匹配结果。

## 3. 数值与事务不变量

1. **时间窗安全**：所有 `telemetry_ts > cutoff_ts` 的记录必须在入口阶段隔离，严禁进入统计或排序得分。
2. **掩码零贡献**：`slot_mask == 0` 的空托盘与故障探头槽位对计数、方差、归一化分母与梯度总和的贡献恒为 `0.0`。
3. **跨模式等价**：单批、微批与乱序分片归约的得分与先验参数最大绝对差值 `<= 1e-12`。
4. **并发与幂等**：`expected_lock_rev` 不匹配返回 409 冲突并保持台账不变；相同 `idempotency_key` 与载荷哈希重放返回幂等回执。
