# Milestone 6：大白话学习笔记

> M4 是“安全流程怎么走”，M5 是“资料和历史放在哪里、怎么找”，M6 则开始回答：很多人同时来用时，怎样接单、排队、扛故障，并知道系统刚才发生了什么？

## 先用一句话说清楚

M6 把前面的演示包在一个本地 HTTP 服务外面：客户端通过 API 交任务，服务确认身份和权限，按同步或异步方式执行检测，保存运行状态，并提供基本指标和关联日志。

它是可测试的单机服务原型，不是已经部署好的多节点生产平台。

## 用小餐馆来理解

- **API** 是前台菜单：说明可以点什么、要交哪些信息、会收到什么结果。
- **身份认证** 是看会员卡：服务器根据 bearer token 查租户、用户和角色；客人不能在订单里自己写“我是管理员”。
- **异步队列** 是取号单：前台先收单，不必让客人一直站着等检测器完成。
- **worker** 是后厨：固定数量的厨师取号做事。
- **背压** 是队伍太长时暂停收新单：告诉客人稍后再来，而不是无限收下、最后全部超时。
- **检测器** 是一个可能暂时坏掉的设备：超时、错误或输出格式不对时，系统不能假装结果是安全。
- **指标和 trace** 是厨房计时表和订单追踪号：能看整体繁忙程度，也能跟进某一单的处理过程。

## 一个异步请求会经过哪里？

```text
POST /v1/runs
  ↓
HTTP middleware：生成/接收 correlation ID 和 traceparent，记录请求耗时
  ↓
Bearer token → tenant / subject / roles → 限流与角色检查
  ↓
检查幂等键，再检查队列容量
  ↓
SQLite 记录 QUEUED → 放入有界队列
  ↓ 返回 202 和 run_id
固定 worker 取任务：RUNNING
  ↓
有界线程池调用同步 detector → 写检测审计事件和指标
  ↓
保存 COMPLETED / NEEDS_REVIEW / FAILED_CLOSED / CANCELLED
  ↓
客户端用 GET /v1/runs/{run_id} 查状态，或 GET .../trace 看事件顺序
```

建议先看 [`API.md`](./API.md) 了解外部合同，再从 [`src/api.py`](./src/api.py) 的 `create_app` 开始，之后顺着 [`src/worker.py`](./src/worker.py) 的 `submit`、`_worker` 和 `_detect_with_retry` 读下去。

## 为什么要“有界队列”和“背压”？

如果检测器每秒只能处理 2 单，但前台每秒收 100 单，无限排队只会让等待时间越来越长，内存和数据库也会持续增加。

- `queue_capacity` 限制“正在等着处理”的数量。
- `worker_count` 限制同时执行任务的 worker 数。
- 所以此实现里同时被接受的工作量大致不超过 `queue_capacity + worker_count`。
- 队列满了，API 返回 `429 QUEUE_CAPACITY_EXCEEDED` 和 `Retry-After`，而不是悄悄把任务丢掉。
- 租户限流按经过验证的租户身份计数，不相信请求正文里的租户名字。

这里的队列和限流是单进程内的；重启后不会像 Kafka 或托管任务队列那样继续消费原队列。

## 幂等：重试提交不要产生两张订单

客户端发出提交请求后，可能因为网络问题没收到回应，于是又发了一次。`Idempotency-Key` 像订单号：

- 同一个租户、同一个 key、同样的输入：返回原来的运行。
- 同一个 key、却换了输入：返回冲突，避免误把新任务当成旧任务。
- 幂等键不是身份认证，也不是权限审批；它只控制重复提交行为。

## 超时、重试、取消和断路器

### 超时与重试

detector 是同步函数，放在线程池里执行。Python 的等待超时只能停止“继续等结果”，不能安全地杀掉已经运行的线程。

因此：

- 普通 detector 异常可以按上限重试并逐步等待。
- detector 超时不自动重试，因为旧调用可能仍占线程；再启动一个调用会加剧拥堵。
- 输出格式不对、调用失败或结果缺失，都不能变成 `BENIGN`。

### 取消

- 还在队列里的任务可以取消，不再交给 detector。
- 正在运行的同步 detector 只能合作式取消：等调用返回后，服务再把结果标为取消，不接着执行后续工作。

### Circuit breaker（断路器）

把它想成电路保险丝：

1. **CLOSED**：正常尝试调用。
2. 连续失败到阈值后进入 **OPEN**：暂时拒绝调用，保护已经故障的 detector。
3. 等待恢复窗口后进入 **HALF_OPEN**：只放一个探测请求试试看。
4. 探测成功回到 CLOSED；失败就重新 OPEN。

单个 half-open 探测可以避免恢复瞬间所有请求一起冲向 detector。断路器不是备用 detector，也不会“失败时允许通过”。

### 失败时安全降级

- 同步检测不可用：返回经过清理的 `503 SECURITY_CHECK_UNAVAILABLE`。
- 异步检测不可用：运行标成 `FAILED_CLOSED`，检测标签是 `UNAVAILABLE`。
- policy 读到检测不可用：返回 `BLOCK`。

可以记成一句话：**没得到可信检测结果，不等于检测通过。**

## Observability：如何知道刚才发生了什么？

### 日志像每张订单的时间线

JSON 日志采用字段 allowlist，重点保留 correlation ID、trace ID、span ID、状态和耗时等元数据；请求正文、提示词、token、租户 ID 等不应进日志。

合法的 W3C `traceparent` 可以把上游 trace 带进来。服务返回一个新的子 span，并在异步 run 里继续链接 HTTP span、agent span 和 detector span。M6 只做了可关联的结构化 span 日志，并没有导出到 OTLP 或接入集中式 trace backend。

### Prometheus 指标像餐厅仪表盘

受保护的 `GET /metrics` 提供 process-local 指标，例如：

- HTTP 请求计数和耗时直方图。
- detector 调用次数、结果和耗时。
- 队列等待数、worker 数。
- 队列拒绝、租户限流拒绝。
- 断路器处于 OPEN / HALF_OPEN 的状态。
- 各终态运行计数。

Grafana 示例在 [`observability/agentshield-dashboard.json`](./observability/agentshield-dashboard.json)，排查步骤在 [`observability/RUNBOOK.md`](./observability/RUNBOOK.md)。

指标是单进程内的：重启会重置；如果开多个服务进程，当前代码不会自动合并它们的计数。

## 安全边界和重要限制

- `/v1/policy/decisions` 读取服务端保存的检测结果，不信任调用者自己提交的 label。
- 当前服务只做检测、记录和策略判断，不连接真实账户，也不执行外部工具。
- 默认 detector 是 M4 的固定字符串标记 detector，不是自动加载 M3 LoRA 的在线服务。
- M6 worker 调用 M5 的上下文格式化器，但当前 API 创建的检索证据列表是空的；M5 RAG demo 和 M6 API 还不是一条完整的在线检索服务链。
- SQLite、队列、限流、指标和断路器都是本地/单进程方案。生产多副本需要重新设计数据库、任务队列、限流、身份、追踪和运维。
- M6 的异步队列不是分布式 broker；进程重启时未完成的持久化运行会被标成失败关闭，不会自动从队列恢复执行。
- 这个 dashboard/runbook 是教学用基础设施示例，不等于已经订好 SLO、压测预算或真实生产告警。

## 代码地图：循序渐进地读

1. [`src/models.py`](./src/models.py)：API 要求和返回的数据形状。
2. [`src/auth.py`](./src/auth.py)：bearer token 如何映射到服务端身份。
3. [`src/api.py`](./src/api.py)：路由、权限检查、错误转换、trace context。
4. [`src/controls.py`](./src/controls.py)：租户限流和断路器状态。
5. [`src/worker.py`](./src/worker.py)：队列、worker、线程池、超时、取消和重试。
6. [`src/store.py`](./src/store.py)：运行状态和顺序审计事件如何存进 SQLite。
7. [`src/observability.py`](./src/observability.py)：指标、JSON span 和路由标签清理。
8. [`tests/test_service.py`](./tests/test_service.py)：把队列满、错误、超时、断路器恢复、trace 串联等行为当成可执行规格。

运行本地服务和合成压测的命令见 [`README.md`](./README.md)。测试：

```bash
pytest milestones/milestone6/tests -q
```

## 自测

1. 队列满了为什么应该拒绝，而不是无限接收？
2. 为什么 detector timeout 后不一定适合立刻重试？
3. 如果 detector 不可用，为什么 policy 结果应该是 BLOCK？
4. correlation ID 和 metrics label 的用途有什么不同？
5. 当前实现能不能算真正的分布式 tracing 和多节点任务队列？

### 参考答案

1. 无界堆积会让等待时间和资源占用持续增加；背压让客户端知道稍后重试。
2. 同步调用的线程可能还在执行，立刻重试可能多占一个资源槽。
3. 没有可信检测结论就不能当作安全通过。
4. correlation ID 用来追踪某一单；metrics label 用来汇总很多单，不能带每单唯一 ID，否则会产生无限高基数。
5. 不能；这是单进程 demo，span 记录在日志里，没有 OTLP 后端，队列也不是分布式 broker。
