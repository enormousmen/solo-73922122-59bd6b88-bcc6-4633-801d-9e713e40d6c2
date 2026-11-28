# 双节点训练调度台（Flask + Docker Compose）

一个单文件调度核心 + Flask 页面的模拟系统：集群固定有 `node-1`、`node-2` 两台模拟训练节点，每台节点同一时刻最多执行一个任务。页面可提交双机单/单机单、把单机单标记为不可暂停、结束任务、按节点暂扣或放行回执、模拟保存失败，并实时查看节点归属、训练步数、保存点、回执围栏和调度事件。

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

## 主要 HTTP API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/state` | 完整调度状态 JSON |
| `POST` | `/api/jobs` | 提交任务：`{"kind":"dual|single","pausable":true,"target_steps":0}` |
| `POST` | `/api/jobs/<id>/end` | 结束任务 |
| `POST` | `/api/nodes/<id>/hold` | `{"hold":true|false}` 暂扣/取消暂扣后续回执 |
| `POST` | `/api/nodes/<id>/release-receipts` | 放行该节点所有暂扣回执，可传 `{"unhold":true}` |
| `POST` | `/api/nodes/<id>/fail-save` | `{"enabled":true|false}` 设置/取消模拟保存失败 |
| `POST` | `/api/receipts/<id>/release` | 放行单张暂扣回执 |
| `POST` | `/api/tick` | 手动推进模拟 tick：`{"count":N}` |
| `POST` | `/api/reset` | 清空并重置演示状态 |
| `GET` | `/healthz` | 健康检查 |

HTML 表单使用同名无 `/api` 路由，提交后重定向回首页。

## 代码结构

```text
app.py                  # Flask 路由、后台 tick 线程
scheduler_core.py       # 无线程框架依赖的调度状态机和规则
templates/index.html    # 服务端渲染的调度页
static/style.css        # 页面样式
scripts/smoke_http.py   # 真实 HTTP 链路冒烟试跑
tests/test_scheduler.py # 调度规则单元测试
Dockerfile
docker-compose.yml
```

## 交付前验证

已在本工作区执行：

```bash
python3 -m py_compile app.py scheduler_core.py scripts/smoke_http.py
python3 -m unittest discover -s tests -v
```

结果：8 个调度规则测试全部通过，覆盖遮挡回填及阻挡者结束后的检查点切换、双机齐机启动、保存失败后续跑、暂扣阻塞、旧回执拒绝、结束任务围栏和双机完成后续跑。

另用临时安装的 Flask 3.1.3 启动真实 HTTP 服务并运行 `scripts/smoke_http.py`，关键实际输出为：

```text
[dual-start] D-003 running nodes= ['node-1', 'node-2']
[paused] S-001 paused checkpoint= 3 S-002 paused checkpoint= 3
[after-dual-end] S-001 running step= 3 S-002 running step= 3
[start-failure] D-003 start_failed 节点 node-2 保存失败
[resume-after-failure] S-001 running step= 3 resumes= 1 ; S-002 running step= 3
[one-tick-later] S-001 step= 4 ; S-002 step= 4
[stale-receipt] R-0001 stale node-1-owner= 可暂停单机单 S-001
HTTP_TRIAL_OK
```

同时验证了 `/` 返回 200、关键中文控件存在、HTML 表单 POST 返回 302、`/static/style.css` 返回 200，并用 PyYAML 解析 `docker-compose.yml` 通过。

## 未完成 / 环境限制

- 当前交付环境没有 `docker` / `docker compose` 可执行程序和 Docker daemon，因此**未能在这里实际执行 `docker compose up --build`**；已提供标准 `python:3.11-slim` 镜像和 Compose 健康检查，并完成 YAML 语法解析。
- 节点是进程内确定性模拟，不是真实 GPU/NCCL/SSH 训练进程；“保存”和“停算”由 tick 推进。
- 状态保存在内存中，容器重启会清空演示数据；没有登录鉴权和多用户协作锁。
- 为避免演示状态无限增长，事件和旧回执只保留最近一部分。
