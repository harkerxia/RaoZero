# PROGRESS

最后更新：2026-12-02

## 当前阶段

阶段 1：环境搭建（WSL2 + JAX GPU + AverageJoe 跑通）

## 已完成

- [x] 调研与路线确定（详见 `README.md`）。
- [x] 建立项目文档：`README.md`、`PROGRESS.md`、`CLAUDE.md`；在 `AGENTS.md` 末尾加入项目文档指引。
- [x] 盘点数据：MeltedToast 6,574 局（格式已确认）、`replays_old.rar`（212,290 局旧回放）、`metadata.rar`（多位顶尖玩家元数据）。
- [x] 清理仓库：删除 sklearn 时期的产物和脚本、generals-events、回放下载脚本、早期报告和 Zerov3 本地副本，只保留文档和 `data/`。
- [x] 重新初始化 git 并完成 initial commit（作者 harkerxia）。

## 下一步

1. **WSL 环境**（在 WSL 里的 Claude Code 中完成）
   - 仓库位于 WSL 磁盘 `~/RaoZero`，`data/raw/` 已复制过来。
   - 配置 `%UserProfile%\.wslconfig`：内存约 12GB，并设置 swap（改完需在 PowerShell 执行 `wsl --shutdown`）。
   - `nvidia-smi` 在 WSL 中能看到 GPU（用 Windows 驱动，不要在 WSL 里装 Linux 驱动）。
   - Python ≥3.11 虚拟环境（`~/venvs/raozero`）+ 支持 Blackwell（sm_120，CUDA ≥12.8）的 JAX GPU 版。
   - 验证：`python -c "import jax; print(jax.devices())"` 能看到 GPU，并跑一个小矩阵乘法确认能在 GPU 上计算。
2. **拉取代码**：把 `AverageJoe` 和 `generals-bots`（dev 分支）克隆到 `RaoZero/third_party/` 下，执行 `pip install -e`。
   - 验证：用小配置（S）跑通几轮训练，记录每秒步数和显存占用。
3. **数据管线**：把 MeltedToast 回放、公开数据集和自有回放转成统一格式。
   - 验证：用模拟器重放回放，检查对局结果与原始记录一致。
4. **BC**：在 AverageJoe 的 Transformer 上实现监督训练（先大数据预训练，再用 MeltedToast 微调），加入开局锁定，然后上线测试。

## 未决问题

- AverageJoe 是否公开了模型权重（README 未说明）。
- MeltedToast 回放跨 2019–2024 年，需要确认各时期规则版本（优先级机制）的差异，以及是否需要按时间筛选。
- `replays_old.rar` 的来源、年代、玩家水平分布待核实（需在 WSL 中解压后统计）。

## 注意事项

- 不要提交任何 generals.io `user_id`。自己的 ID 用环境变量传入（Zerov3 的 `utils/online.py` 里写死了原作者的默认 ID，参考时注意）。
