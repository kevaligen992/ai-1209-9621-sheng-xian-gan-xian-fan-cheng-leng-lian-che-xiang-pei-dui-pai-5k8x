> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Freshline Backhaul Sort (`freshline_backhaul_sort`)

面向生鲜冷链干线运输返程空车配货排序推荐系统：跨分拨站合批聚合车厢载重、温区与时效特征，对新开线路执行冷启收缩先验修正，严格屏蔽空托盘槽位与未来调度时间窗泄漏，保障单条、微批、全批与乱序多站分片归约一致，并基于 SQLite WAL 台账实现冷启修正版本回滚、乐观锁并发控制与幂等重放。

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m freshline_backhaul_sort.cli demo
PYTHONPATH=src python3 -m freshline_backhaul_sort.cli bench --items 400
PYTHONPATH=src python3 -m freshline_backhaul_sort.cli fault-replay

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m freshline_backhaul_sort.cli serve --host 0.0.0.0 --port 8000
```

## 目录结构

- `src/freshline_backhaul_sort/hub_reefer_feed/`: 分拨站返程车厢候选接驳、时间窗围栏、空托盘识别与确定性切批
- `src/freshline_backhaul_sort/empty_pallet_mask/`: 温区/距离特征标准化、空托盘零贡献掩码与平直线路方差保护
- `src/freshline_backhaul_sort/backhaul_pair_sum/`: 跨站返程配对打分、溢出保护与主键顺序无关归约
- `src/freshline_backhaul_sort/coldlane_prior_step/`: 新开冷链线路经验贝叶斯冷启梯度累积、裁剪与衰减更新
- `src/freshline_backhaul_sort/spoilage_bias_gate/`: 货损风险异常门控、离群分拨站阻尼与陈旧校准版本围栏
- `src/freshline_backhaul_sort/dispatch_wal_ledger/`: SQLite WAL 调度台账、乐观锁提交、幂等去重与版本回滚隔离
- `src/freshline_backhaul_sort/lane_parity_probe/`: 跨模式数值等价性探针与 O(N) 内存基准校验
- `src/freshline_backhaul_sort/coordinator.py`: 端到端返程配对排序编排器
- `src/freshline_backhaul_sort/http_api.py`: 纯标准库 `ThreadingHTTPServer` 诊断与调度服务
- `src/freshline_backhaul_sort/cli.py`: 命令行入口（`demo` / `bench` / `fault-replay` / `serve`）

## 快速运行

全部逻辑仅依赖 Python 3.11 标准库，无需安装任何第三方包：

```bash
# 运行全量单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 演示多站合批排序与冷启更新
PYTHONPATH=src python3 -m freshline_backhaul_sort.cli demo

# 执行 400 条车厢负载的 O(N) 内存与吞吐基准探针
PYTHONPATH=src python3 -m freshline_backhaul_sort.cli bench --items 400

# 执行故障注入与版本回滚重放
PYTHONPATH=src python3 -m freshline_backhaul_sort.cli fault-replay

# 启动 HTTP 服务（容器内监听 8000，宿主默认映射 18380）
PYTHONPATH=src python3 -m freshline_backhaul_sort.cli serve --host 0.0.0.0 --port 8000
```

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18380` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18380/healthz
docker compose down --remove-orphans -v
```
