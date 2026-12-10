# 系统架构与数值稳定性设计 (`DESIGN.md`)

## 1. 分层子包与单向依赖拓扑

系统按职责拆分为 7 个物理隔离的领域子包，严格遵循单向有向无环依赖，跨子包仅通过 `__init__.py`、`contracts.py` 与 `service.py` 衔接：

1. `hub_reefer_feed`：输入规范化与时间围栏层（零外部模块依赖）。
2. `empty_pallet_mask`：受控掩码标准化层（依赖 `hub_reefer_feed.contracts`）。
3. `backhaul_pair_sum`：跨站确定性配对归约层（依赖 `empty_pallet_mask.contracts`）。
4. `coldlane_prior_step`：新开线路冷启收缩修正层（依赖 `backhaul_pair_sum.contracts`、`empty_pallet_mask.contracts`）。
5. `spoilage_bias_gate`：货损离群阻尼与版本围栏层（依赖 `coldlane_prior_step.contracts`、`backhaul_pair_sum.contracts`）。
6. `dispatch_wal_ledger`：SQLite WAL 事务台账与版本回滚层（依赖 `coldlane_prior_step.contracts`、`spoilage_bias_gate.contracts`）。
7. `lane_parity_probe`：全流程等价性校验与内存探针层（汇总验证前 6 个子包服务）。
8. `load_outlier_quarantine`：载重/运距离群甄别、隔离事件台账与补证放出层（仅依赖 `hub_reefer_feed.contracts` 与 `dispatch_wal_ledger.service` 的载荷哈希工具，不反向依赖排序/冷启层，保证与冷启台账物理解耦）。

## 2. 核心工程约束实现策略

### 2.1 空托盘槽位掩码与缺失哨兵隔离
返程空车厢常含未装货的空托盘槽位或温度探头故障哨兵值（如 `-999.0`、`NaN`）。入口接驳层对无效槽位统一置 `slot_mask = 0` 并清零载荷，下游矩估计、配对得分分母及冷启梯度累加器严格跳过掩码为零的槽位，确保其对样本计数、均值、方差、归一化权重及先验梯度的贡献恒为精确零。

### 2.2 数值稳定性与大偏置防抵消
- 温区偏离与里程吨位等特征可能携带高基数时间或里程偏置，方差累计采用原位中心平移后再求二阶矩，并结合高精累加消除大数吞小数误差。
- 极端打分权重引入最大对数平移与下溢保护，防止指数爆发为 `Inf` 或全体下溢为 `0/0 = NaN`。
- 当线路全部有效车厢温区或载重完全一致时，标准差触发方差下限保护，输出零中心化偏移而不产生除零异常。

### 2.3 跨分拨站合批等价性与顺序无关性
无论是单条流式输入、任意大小的微批切分、乱序到达还是多站分片汇总，系统均按规范化主键排序后归约，并使用十进制高精度累加器汇总跨分片二阶矩与冷启梯度，保证单批、微批与全批结果绝对误差控制在 `1e-12` 以内且排序名次完全一致。

### 2.4 WAL 乐观锁、幂等重放与冷启版本隔离
冷启参数提交通过 SQLite WAL 的 `BEGIN IMMEDIATE` 事务检查 `expected_lock_rev` 与 `idempotency_key`。重复重放相同载荷返回已提交回执而不重复叠加梯度；冲突版本触发回滚；执行版本回滚时将中间版本及关联分片标记为已撤回，恢复目标版本快照并推进版本围栏，从入口门控彻底拦截滞后到达的旧版本分片。

### 2.5 载重/运距离群甄别、隔离事件溯源与补证一次性
- **稳健统计而非均值阈值**：每条干线在有效（未掩码）槽位上分别对 `load_kg` 与 `distance_km` 计算中位数与 MAD（×1.4826，带 `mad_scale_floor` 下限）。MAD 不被单个极端值带偏，从而区分"真重货"（落在线路稳健分布内的高载重）与"坏读数"（稳健 z 超 `robust_z_cap` 或突破物理硬上限）。新开干线样本数低于 `min_lane_sample` 时尺度不可信，极端读数一律 `QUARANTINED` 待补证，避免不可验证读数带偏整批。
- **全程留痕、系统自定去向**：每个判定附带双通道中位数、MAD 尺度、稳健 z、硬上限命中标记、原因码与 SHA-256 `evidence_digest`，输出可审计的 `CLEARED`/`QUARANTINED` 去向，杜绝无依据扣车或放行。
- **异常件零侵入排序**：协调器在矩估计之前按隔离台账剔除槽位，被隔离车不进入均值/方差、logit、softmax 归一化分母与冷启梯度；其余车辆在共享全量排序上的相对名次保持不变，`rank_index` 不被异常件改写。
- **双台账解耦**：隔离判定写入独立的仅追加 `quarantine_events` 表，`TRIAGE` 事件不推进任何锁；只有补证 `RELEASE`/`REJECT` 推进隔离台账自己的 `lock_rev`。冷启先验版本与隔离状态互不修改，冷启回滚后隔离事件流仍然完整。
- **状态机与补证一次性**：合法迁移仅为 `NEW→CLEARED|QUARANTINED`、`QUARANTINED→RELEASED|REJECTED`；终态不可再补证。补证事件带独立 `idempotency_key` 与载荷哈希，重放返回原回执且不追加第二条事件，键复用但载荷不同则冲突报错。
- **事件溯源与对账**：当前状态是事件流按 `seq` 的归约结果，`replay_state()` 重建结果须与在线快照逐键相等；`reconcile_dispatch_list()` 校验发车清单中不存在被隔离/驳回件、已放出件必须在清单内、清单内每键都在台账中，任何不一致都显式暴露。
- **O(N) 资源边界**：甄别按线分组单遍扫描、台账每条槽位恒定事件行数，峰值内存随条目线性增长；`quarantine-bench` 以 tracemalloc 守护字节/条与峰值不超过现网上限。
