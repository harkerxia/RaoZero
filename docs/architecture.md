# RaoZero 架构说明

最后核对：2026-12-06。

本文按当前工作区源码说明模块职责、依赖和数据流。实验结果见 [experiments.md](experiments.md)；项目目标与启动约定见 [README](../README.md)，当前进度和原始记录见 [PROGRESS](../PROGRESS.md)，协作规则见 [AGENTS](../AGENTS.md)。

PROGRESS、AGENTS、CLAUDE 以及 third_party/external/data/checkpoints 仅保存在本地，不随 Git 提交；本文中指向这些内容的链接需要本地文件已经恢复。

本次仅新增详细文档，根目录原有文档尚未迁移或缩减。后续改动实现时，应同步核对本文；当前代码和显式配置决定实际运行行为。

## 1. 整体关系

RaoZero 是项目，`raobot` 是自己的 Python 包。启动脚本、模型、联网模块与第三方库在同一个 Python 进程中协作；真实匹配和对局结算由 generals.io 官方服务器负责。

```mermaid
flowchart TD
    RAW[人类原始回放] --> CONVERT[convert.py 校验与转换]
    CONVERT --> DATA[处理后的地图和动作序列]
    DATA --> BC[bc.py 监督学习]
    BC --> WEIGHT[BC 权重]
    WEIGHT --> PPO[ppo.py 自博弈]
    PPO --> EVAL[evaluate.py 对战评测]
    EVAL --> BEST[选择权重]
    BEST --> ONLINE[online.py 线上模型与运行编排]
    BEST --> PLAY[play.py 本地对弈]
    ONLINE --> CLIENT[client.py 会话与事件接收]
    CLIENT --> PROTOCOL[protocol.py 事件参数与发送]
    PROTOCOL --> SERVER[官方服务器]
    SERVER --> CLIENT
    ONLINE --> POLICY[policy.py 共享选步]
    PLAY --> POLICY
    PPO --> POLICY
```

图中省略的公共依赖是：`settings.py` 提供公共设置，`rules.py` 区分规则，`upstream.py` 选择上游源码；AverageJoe 提供模型与 PPO 内循环，generals 引擎提供状态、观测、地图和模拟。

## 2. 自有模块分工

| 模块 | 负责的内容 | 主要使用者 |
|---|---|---|
| [settings.py](../raobot/settings.py) | 根路径、棋盘尺寸、模型配置/权重路径、启动默认值、读取本地凭据 | 各入口及公共模块 |
| [upstream.py](../raobot/upstream.py) | 显式加入选定上游路径，检查是否已经导入其他副本 | 需要上游库的模块 |
| [rules.py](../raobot/rules.py) | `REPLAY` 和 `CURRENT` 两套规则参数 | BC、PPO、评测、试玩 |
| [policy.py](../raobot/policy.py) | 动作屏蔽 `blocked`、部署选步 `select`、推理选择 `choose` | PPO、评测、试玩、线上 |
| [protocol.py](../raobot/remote/protocol.py) | 唯一的 Socket.IO 事件与参数顺序；命令方法只发送 | `Client` |
| [client.py](../raobot/remote/client.py) | 连接、等待开局、接收更新、动作换算、单局结束及断线检测 | 线上入口 |
| [state.py](../raobot/remote/state.py) | 合并服务器地图增量，将地图、分数和迷雾转换为引擎 Observation | `Client` |
| [online.py](../raobot/remote/online.py) | `Bot` 模型适配、CLI、加载账号、重连重排、对局日志 | `online.sh` 或模块命令 |
| [play.py](../raobot/play.py) | 本地对弈 CLI、窗口环境和日志目录 | `play.sh` 或模块命令 |
| [convert.py](../raobot/convert.py) | 读取回放、重放校验、转换标签和元数据 | 数据准备 |
| [bc.py](../raobot/bc.py) | 数据筛选、并行重放、增强、监督损失、验证和续训 | BC 训练、验证地图加载 |
| [ppo.py](../raobot/ppo.py) | 价值头预热、PPO 分段编排、存档、评测、选模型和停止条件 | 强化学习实验 |
| [evaluate.py](../raobot/evaluate.py) | 真实地图换边对战、胜负和行为统计 | 手动评测、PPO 段间评测 |
| [demo.py](../raobot/demo.py) | 从线上日志重建特征并展示网络计算 | 分析与学习 |

`raobot/__init__.py` 仅暴露 `ROOT`。普通包导入不改模块搜索路径，也不加载 JAX。共享策略在 `policy.py`，训练和线上推理不会为了调用选步函数而导入 pygame 窗口。

联网的 online、client、protocol、state 四个模块统一放在 `raobot/remote/`；该子包的 `__init__.py` 同样只作标记。启动使用 `online.sh` 或 `python -m raobot.remote.online`。

## 3. 两个上游各自做什么

| 上游 | 本地位置 | 提供的能力 |
|---|---|---|
| generals 引擎 | `third_party/generals-bot/` | 游戏状态与规则、战争迷雾观测、合法动作、地图生成、规则 bot、GUI 资源 |
| AverageJoe | `third_party/AverageJoe/` | 特征和历史记忆、Transformer、模型加载、PPO/GAE 更新、评测工具与人机窗口 |

唯一引擎来自原 legacy 副本，基于提交 `9a9c1eb`。它同时保留历史规则和当前规则支持。原 master 对照目录已删除，转换、BC、PPO、评测、试玩、上线均使用这一个引擎。

本地目录名是 `generals-bot`，Python 导入名仍为 `generals`，上游项目及 Python 发行包名称仍为 `generals-bots`。

AverageJoe 固定提交为 `5041e635dcf6c87b8b844cb2e244ad3e0abe40d7`，本地修改记录在 [external/patches/averagejoe.patch](../external/patches/averagejoe.patch)。联网代码由 RaoZero 的 `raobot/remote/` 提供；引擎的 remote 目录及兼容入口已删除，上游代码不再反向导入项目客户端。

`upstream.activate()` 将选定的引擎、其回放校验工具及 AverageJoe 加入搜索路径，并拒绝混用已导入的其他同名副本。2026-12-06 已移除逐文件源码哈希锁与相应校验命令；依赖版本、上游提交和补丁分别由 `pyproject.toml` 与 README 记录。

## 4. 从启动到发出一步走法

### 启动

```text
online.sh
  → 指定 Python、设置显存预分配选项、传递参数
  → online.parse_args()
  → Bot 加载权重并预热推理
  → Client 连接服务器
  → protocol 方法发送天梯或私房请求
  → client.play() 等待并运行一局
  → online 保存日志、继续排队或重连
```

`online.sh` 与直接运行 `online.py` 都默认使用 PPO `checkpoints/ppo/ppo1/best.eqx`；`--bc` 切换为 `checkpoints/bc/bc_long3/bc.eqx`。默认进入主站私房 `raozero`，`--1v1` 选择天梯。局数为 0 表示持续运行。

`play.sh` 和 `play.py` 默认使用 BC 权重。Shell 负责生成或传入种子；本地入口按明确参数构造环境、加载模型并运行窗口，没有运行时替换上游函数或切换进程工作目录。

### 每一步

```text
官方 game_update
  → GeneralsIOstate 应用地图差分，生成玩家观测
  → online.pad 补齐到 24×24
  → obs_to_array + augment_obs 更新显式历史记忆
  → 模型输出策略分数
  → policy.choose / select 选步
  → client._generate_action 换算为真实地图格子编号
  → protocol.attack 发送动作
```

线上补齐方式与训练对应：地图外可见部分表现为山，雾中的部分表现为未知障碍。每局开始时重置观测记忆。

对局中断开、会话 sid 改变或 10 秒收不到消息时，该局记为 `disconnected`；运行编排关闭旧客户端，等待 10 秒后重建连接并重新加入。

## 5. 模型接口与学习衔接

模型使用 AverageJoe 的 `L_7d_gae90` 结构，约 1,535 万参数：7 层 Transformer、宽度 448、8 个注意力头、3×3 patch，输入补齐到 24×24。

| 输入或输出 | 形状或含义 |
|---|---|
| 空间输入 | 38×24×24：当前观测、累计已见区域/地形、敌兵最后可见信息、时间/坐标和双方最近 7 步兵力变化 |
| 对手统计历史 | 2×512：对手总兵力和领地历史 |
| token 序列 | 64 个地图块、2 个统计历史 token、1 个价值 token，共 67 个 |
| 策略输出 | 9×576=5,184 个槽位：4 方向×全兵/半兵，以及每格一个等价的不动槽位 |
| 价值输出 | 128 档收益分布及其期望，范围为 [-1,1] |

历史信息由 `augment_obs` 显式维护；模型没有跨步传递的可学习循环隐藏状态。当前部署依据策略选下一步，没有用价值头做显式搜索。

BC 与 PPO 共用网络结构、特征、动作编号和 `.eqx` 参数格式。BC 模仿筛选后的人类动作，价值头同时使用双方视角的胜负标签；PPO 从 BC 权重开始，在自己产生的局面里学习胜负后果。

`RaoTransformer` 在原网络分数上添加公共 `blocked()`，没有新增可训练参数，因此 PPO 权重仍可由普通 AverageJoe 模型加载。工程改动需要继续守住这一兼容关系。

## 6. 规则和选步的边界

| 场景 | 使用规则 |
|---|---|
| 人类历史回放校验、BC 重放 | `REPLAY`：旧移动优先级，关闭 general_trade |
| PPO、正式离线对战评测、本地试玩默认值 | `CURRENT`：新移动优先级，开启 general_trade |
| 本地复现历史规则 | `play --rules replay` |
| 线上对局 | 官方服务器结算，客户端负责观测和动作 |

训练与部署共享以下屏蔽：撞不下的中立塔、撞不下的 ≤3 兵敌方格，以及第一个之外的 575 个不动槽位。

部署还会：优先直接吃掉可见敌王；开局前 24 步仅在不动概率超过 0.8 时等待；开局后有允许的走法就不停。训练仍按分布随机采样，不强制后两类部署选择。

因此，比较模型实力时需要同时记录权重、规则与选步方式。网络分布、部署走法和实战成绩是不同层次的观察。

## 7. 协议参数

所有请求在 `Protocol` 中定义。命令方法只发送，接收和对局事件由 `Client` 统一管理。NBK 对应 `bot_key`，从环境变量或本地 `.env` 的 `GENERALS_BOT_KEY` 读取；账号 ID 从 `GENERALS_USER_ID` 读取，环境变量优先。文档只记录字段名，不记录真实值。

下表 `null` 对应 Python `None`；颜色默认也是 `None`。

| 操作 | 事件 | 参数顺序 |
|---|---|---|
| 设置名字 | `set_username` | userId, username, nbk, detectionKey |
| FFA | `play` | userId, nbk, color, detectionKey |
| 1v1 | `join_1v1` | userId, nbk, color, detectionKey, allowBot |
| 随机/指定队伍 2v2 | `join_team` | teamId（随机时 null）, userId, nbk, color, detectionKey |
| 随机 Big Team | `play_big_team` | userId, nbk, color, detectionKey |
| 指定 Big Team | `join_big_team` | teamId, userId, nbk, color, detectionKey |
| 私房 | `join_private` | roomId, userId, nbk, detectionKey |

`detectionKey` 默认 `None`，`allowBot` 默认 `True`，协议形状参考本地保存的 `main.js`。有无占位与服务器是否要求非空 key 是不同问题；没有在本次文档整理中做官方服务端联调。

`attack` 当前发送 from/to/half 三个参数，尚未增加参考 JS 中的 attackIndex。`leave_game`、投降、撤回、清空队列等按各自签名发送，不额外添加 detectionKey。

FFA、2v2 和 Big Team 已有请求方法；当前模型、服务器观测适配与对局入口仍为 1v1。超过 24 的地图会离开并计为失败。

## 8. 数据、模型和外部资料

| 位置 | 用途 |
|---|---|
| `data/raw/` | 正式使用的 MeltedToast 原始回放 |
| `data/processed/` | 当前保留 MeltedToast 的地图、动作、胜负及筛选元数据；HF 可重新生成 |
| `checkpoints/bc/` | 各次 BC 实验的权重、续训状态和训练日志 |
| `checkpoints/ppo/` | 各次 PPO 实验的权重、续训状态、训练与评估记录 |
| `checkpoints/logs/` | online 线上对局日志、play 本地试玩日志 |
| `checkpoints/cache/jax/` | PPO 按需生成的编译缓存；现有缓存已于 2026-12-06 删除，不包含模型权重或训练进度 |
| `external/data/` | 暂存外部原始数据：HF Parquet 和 ResBot ZIP；convert 的 HF 分支从这里读取 |
| `external/references/` | 协议参考 bot 等外部资料 |
| `external/patches/` | 对上游源码的本地修改补丁 |
| `third_party/` | 实际运行的两个上游代码库 |

外部 ZIP 不会自动进入训练或运行依赖。`checkpoints/bc/bc_long3/bc.eqx` 是正式 BC，`checkpoints/ppo/ppo1/best.eqx` 是当前默认线上 PPO；后者对应第一晚第 3,582 轮，最后一轮续训状态则在 `checkpoints/ppo/ppo1/state.eqx`，二者用途不同。

BC 的续训状态包含重放位置，已有精确续训测试。PPO 状态保存网络、优化器和轮数/评测元数据，分段重新建立环境，未保存完整进行中局面、精确 RNG 或跨段 EMA；不能将其描述为逐步精确恢复。

## 9. 环境和验证入口

Python/JAX 等直接依赖由 [pyproject.toml](../pyproject.toml) 管理；开发训练使用 Python 3.12 和 WSL/Linux。README 保存环境安装与启动用法，pytest 已关闭磁盘缓存。

```bash
python -m pytest tests -q
python -m unittest discover -s tests -p test_online_protocol.py -v
```

这两个命令分别检查整体回归和轻量协议。历史验证范围及结果见 [实验记录](experiments.md#7-工程验证记录)。开发、训练和运行统一在 WSL 原生目录 `~/RaoZero`。虚拟环境 `~/venvs/raozero` 中 raozero 与 generals-bot 两个可编辑安装都指向这里（2026-12-07 起），从任意目录导入 `raobot`、`generals` 都会得到这份源码。
