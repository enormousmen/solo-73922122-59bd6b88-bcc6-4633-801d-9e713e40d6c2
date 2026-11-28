# 双节点训练调度台（Flask + Docker Compose）

一个单文件调度核心 + Flask 页面的模拟系统：集群固定有 `node-1`、`node-2` 两台模拟训练节点，每台节点同一时刻最多执行一个任务。页面可提交双机单/单机单、把单机单标记为不可暂停、结束任务、按节点暂扣或放行回执、模拟保存失败，并实时查看节点归属、训练步数、保存点、回执围栏和调度事件。

本版本重点解决**长队下短单及时补位**：即使一万笔不可暂停单挡在短单前面，节点一空出来仍能在当拍 O(1) 派发最早排队的可暂停短单，每拍“训练推进 + 派发”对任务/排队条目的访问有硬预算（默认 32 次，实测稳定在 12 次以内，且与队列长度无关）。

## 启动

### Docker Compose

```bash
docker compose up --build
```

打开 <http://localhost:5000>。

健康检查：

```bash
curl http://localhost:5000/healthz
```

### 本地 Python 运行

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python app.py
```

打开 <http://127.0.0.1:5000>。

也可用确定性 tick 做 HTTP 试跑（不启用后台计时器）：

```bash
SCHEDULER_BACKGROUND=0 SAVE_DELAY_TICKS=1 STEPS_PER_TICK=1 \
  PORT=5000 python app.py

# 另一个终端
python scripts/smoke_http.py
```

## 已实现的调度规则

1. **每台节点一单**：节点有 `idle / running / checkpointing / reserved / dual` 状态和当前租约任务。
2. **提交双机单和单机单**：单机单可勾选“不可暂停”；双机单始终需要两台节点。
3. **遮挡时回填**：队首双机单被不可暂停单机单挡住时，空闲节点会跳过队列后面的不可暂停单，优先接最早的可暂停单机单，避免再增加一个无法抢占的阻挡者。
4. **停止派发并准备双机**：当两台都空闲，或占用者全部是可暂停单机单时，队首双机单进入 `preparing`，不再派发新的单机单；空闲节点立即预留给双机单。
5. **凭回执收回节点**：对运行中的可暂停单机单发起“保存步数并停算”请求后，节点仍归原单所有；只有处理了 `checkpoint_ack`（含保存步数、`stopped=true`、epoch）后，节点才变为预留给双机单。
6. **齐机启动**：两台节点都成为同一双机单的 `reserved` 租约后，才在同一次调度决策中一起进入 `dual/running`。
7. **保存失败处理**：任一节点的保存失败回执被接收后，双机单标记为 `start_failed`；保存失败的模拟进程没有停算，会继续增加步数。
8. **保存点续跑**：已确认并暂停的单机单，在双机单启动失败、被结束或正常完成后，从 `checkpoint_step` 恢复。
9. **旧回执围栏**：每次派发、保存请求、强制结束、失败撤销和续跑都会增加节点 `active_epoch`。放行旧回执时会同时校验 `receipt.epoch == node.active_epoch`、任务归属和节点状态；不匹配则标记为 `stale`，不会释放或改动当前节点。
10. **按节点控制回执**：每个节点可“暂扣回执”；暂扣的回执进入该节点的待放行列表，可整节点放行并取消暂扣，也可单张放行。
11. **模拟保存失败**：每个节点有“模拟保存失败”开关；若当前已有保存请求，也会令本次保存失败，否则作用于下一次保存。
12. **结束任务**：
    - 排队单直接移出队列；
    - 运行中的单机单由用户显式结束并注销节点租约，旧回执随后会被 epoch 围栏拒绝；
    - 暂停单结束后不再续跑；
    - 准备中/运行中的双机单结束后，撤销未完成的保存请求，并让已暂停单机单从保存点续跑。
13. **可观测页面/API**：节点归属、当前步数、保存点、epoch、暂扣/失败标记、任务进度、队列、回执处理结果和事件日志均可见；页面在非填写状态下约每 4 秒自动刷新，填写表单时会暂停刷新。

## 长队回填与每拍访问预算

### 数据结构

排队任务由两条侵入式链表维护，节点和任务对象本身不随队列长度被重复扫描：

1. **提交序链表**：所有排队任务按提交顺序串接，队首和分页浏览都走这条链；
2. **可暂停候选链表**：只包含排队中的可暂停单机单，FIFO。队首双机单被不可暂停租约挡住时，回填直接取候选链表头，**O(1) 跳过整道不可暂停墙**，不再线性扫描一万条挡路单。

活动/准备中的双机单用直接指针索引，取消、完工、启动失败都会同步摘除，消除每拍对全量任务表的遍历。

### 访问计量

`AccessMeter` 只在 `tick()` 推进期间开启，统计对任务字典（`MeteredJobStore` 的每次读写）和排队链表条目（每次链表访问）的访问，遍历、复制和重复访问都计入；快照、队列分页、历史查询等状态查询路径不开启计量，按规则另算。每拍输出一条记录，含 `advance / checkpoint / dispatch` 三个阶段的明细和合计，预算常量为 `TICK_ACCESS_BUDGET = 32`。

### 演示场景（`seed_demo_scenario`）

- 预置 10,000 笔**已结束**单机单（可在“已结束任务查询”分页检索，不进队列）；
- 队首放一笔双机单；
- 其后是 10,000 笔排队的**不可暂停**单机单（长队挡路墙）；
- 再放 300 笔排队的**可暂停短单**，其中一笔为 4 拍长短单；
- `node-1` 运行一笔长挡路单，`node-2` 的预置挡路单在场景开始即完工，当拍就回填第一笔短单。

实测（`STEPS_PER_TICK=3`，每笔普通短单恰为一拍）：

- 连续 100 拍，每拍恰好一笔短单完工并在同拍补上下一笔；第 50、51 拍之间取消最前面的 100 笔可暂停短单后，回填不中断；
- 每拍最大访问 **12 次**（预算 32），100 拍零超标；把挡路墙从 100 笔扩大到 25,000 笔，每拍访问仍是 12 次；
- 长挡路单自然完工的当拍，`node-1` 立即预留给双机单（不再回填新单机单），另一节点若仍在算长短单，则照常发起保存停算；凭有效的 `checkpoint_ack` 回执交接后双机齐机启动，长短单停在确认的保存点，双机结束后从该点续跑。

## 主要 HTTP API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/state` | 完整调度状态 JSON（含每拍访问计量 `access`） |
| `GET` | `/api/queue?offset=&limit=` | 队列按提交顺序分页（状态查询，不计预算） |
| `GET` | `/api/jobs/history?status=&offset=&limit=` | 已结束/完成/取消/启动失败任务分页查询 |
| `POST` | `/api/jobs` | 提交任务：`{"kind":"dual|single","pausable":true,"target_steps":0}` |
| `POST` | `/api/jobs/<id>/end` | 结束任务（运行/暂停/排队均可，带 epoch 围栏） |
| `POST` | `/api/jobs/<id>/cancel` | 取消仍在排队中的任务（运行中任务请用 end） |
| `POST` | `/api/scenario/seed` | 预置长队回填场景，可覆盖各规模参数 |
| `POST` | `/api/scenario/cancel-front` | 取消最前面的 N 笔可暂停排队短单（默认 100） |
| `POST` | `/api/nodes/<id>/hold` | `{"hold":true|false}` 暂扣/取消暂扣后续回执 |
| `POST` | `/api/nodes/<id>/release-receipts` | 放行该节点所有暂扣回执，可传 `{"unhold":true}` |
| `POST` | `/api/nodes/<id>/fail-save` | `{"enabled":true|false}` 设置/取消模拟保存失败 |
| `POST` | `/api/receipts/<id>/release` | 放行单张暂扣回执 |
| `POST` | `/api/tick` | 手动推进模拟 tick：`{"count":N}` |
| `POST` | `/api/reset` | 清空并重置演示状态 |
| `GET` | `/queue`、`/history` | 队列分页页、已结束任务查询页（HTML） |
| `GET` | `/healthz` | 健康检查 |

HTML 表单使用同名无 `/api` 路由，提交后重定向回首页。

## 代码结构

```text
app.py                        # Flask 路由、后台 tick 线程
scheduler_core.py             # 无线程框架依赖的调度状态机、链表队列、访问计量
templates/index.html          # 服务端渲染的调度页（场景演示、计量面板）
templates/queue.html          # 队列分页浏览页
templates/history.html        # 已结束任务查询页
static/style.css              # 页面样式
scripts/smoke_http.py         # 真实 HTTP 链路冒烟试跑（原有规则）
scripts/smoke_backfill.py     # 长队回填/取消/计量/回执交接 HTTP 试跑
tests/test_scheduler.py       # 调度规则单元测试（8 项）
tests/test_backfill_scenario.py # 长队场景与 32 次访问预算测试（8 项）
Dockerfile
docker-compose.yml
```

## 交付前验证

已在本工作区执行：

```bash
python3 -m py_compile app.py scheduler_core.py scripts/smoke_http.py scripts/smoke_backfill.py
python3 -m unittest discover -s tests -v
```

结果：**16 个测试全部通过**（原 8 项规则测试 + 8 项长队场景测试）。场景测试覆盖：场景布局与万级已结束历史、100 拍每拍一笔完工并补位、中途取消 100 笔后回填不中断、每拍访问 ≤ 32 次、访问量与队列长度无关、状态查询不耗预算、取消接口约束、挡路单自然完工时优先准备双机并凭保存停算回执交接。

用 Flask 3.1.3 启动真实 HTTP 服务后：

```bash
# 原有规则冒烟
SCHEDULER_BACKGROUND=0 SAVE_DELAY_TICKS=1 STEPS_PER_TICK=1 PORT=5080 python app.py
TRIAL_BASE=http://127.0.0.1:5080 python scripts/smoke_http.py

# 长队回填冒烟
SCHEDULER_BACKGROUND=0 SAVE_DELAY_TICKS=2 STEPS_PER_TICK=3 PORT=5070 python app.py
TRIAL_BASE=http://127.0.0.1:5070 python scripts/smoke_backfill.py
```

关键实际输出：

```text
seed queue total: 10300 pausable: 299
initial node-2 backfill: S-20002
cancel result: 100 queue: 10150 pausable: 149
100 ticks OK: one short per tick, max accesses = 12 <= 32
queue paging OK: total 10099 first position 9001
history paging OK: ended 10000 canceled 100
HTML pages OK: /, /queue, /history
blocker finish tick: 82
receipt handoff OK: dual D-10001 running, S-20181 paused at checkpoint 15
SMOKE_BACKFILL_OK
```

规模不敏感性实测（同样跑 60 拍并中途取消 100 笔）：

| 挡路墙 | 已结束历史 | 任务总量 | 每拍最大访问 | 超标拍数 |
| --- | --- | --- | --- | --- |
| 100 | 10 | 413 | 12 | 0 |
| 10,000 | 10,000 | 20,303 | 12 | 0 |
| 25,000 | 25,000 | 50,303 | 12 | 0 |

另验证了 `/`、`/queue`、`/history` 返回 200 且含中文控件，HTML 表单 POST 返回 302，`/static/style.css` 可用，并用 PyYAML 解析 `docker-compose.yml` 通过。

## 未完成 / 环境限制

- 当前交付环境没有 `docker` / `docker compose` 可执行程序和 Docker daemon，因此**未能在这里实际执行 `docker compose up --build`**；已提供标准 `python:3.11-slim` 镜像（含 `scripts/` 目录）和 Compose 健康检查，并完成 YAML 语法解析与本地等价 HTTP 验证。
- 节点是进程内确定性模拟，不是真实 GPU/NCCL/SSH 训练进程；“保存”和“停算”由 tick 推进。
- 状态保存在内存中，容器重启会清空演示数据；没有登录鉴权和多用户协作锁。
- 为避免演示状态无限增长，事件和旧回执只保留最近一部分；任务全量历史保留在内存并通过分页接口检索，超大规模持久化需要外接存储。
