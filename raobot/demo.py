"""Walk one real position from an online game log through the network, printing every step. For learning only:
reads files, changes nothing.

Usage: python -m raobot.demo [--log checkpoints/logs/online/game_....pkl] [--tick 240] [--model checkpoints/bc/bc_long3/bc.eqx]
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from raobot.upstream import activate

activate()

import argparse
import pickle
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from raobot.settings import ROOT, PAD, GC, CONFIG, BC_MODEL
from raobot.policy import select

from evals.agent import Agent
from networks.common import decode_action, normalize_observations, prepare_action_mask
from networks.transformer import _to_bf16

M = 3  # board padded to 24 x 24, cut into 3 x 3 patches
DIRS = ("上", "下", "左", "右")


def n_params(tree):
    return sum(x.size for x in jax.tree.leaves(eqx.filter(tree, eqx.is_array)))


def board(obs, h, w):
    """The bot's view as text: own army +n, enemy xn, neutral castle cn, mountain ##, fog '·', general G."""
    army, general, castle, mountain = obs[0], obs[6], obs[7], obs[8]
    rows = ["     " + "".join(f"{c:>4}" for c in range(w))]
    for r in range(h):
        cells = []
        for c in range(w):
            a = int(army[r, c])
            if obs[10, r, c]:
                s = ("G" if general[r, c] else "+") + str(a)
            elif obs[11, r, c]:
                s = ("G" if general[r, c] else "x") + str(a)
            elif mountain[r, c]:
                s = "##"
            elif castle[r, c]:
                s = "c" + str(a)
            elif obs[12, r, c] or obs[13, r, c]:
                s = "·"
            else:
                s = "."
            cells.append(f"{s:>4}")
        rows.append(f"{r:>4} " + "".join(cells))
    return "\n".join(rows)


def layer(x, h, w, fmt="{:>4.0f}"):
    return "\n".join(f"{r:>4} " + "".join(fmt.format(float(v)) for v in x[r, :w]) for r in range(h))


def token_name(i):
    if i == 0:
        return "胜负 token"
    if i in (1, 2):
        return ("对手兵力趋势", "对手领地趋势")[i - 1] + " token"
    p = i - 3
    r, c = divmod(p, PAD // M)
    return f"地图块 {p:>2}（第 {M*r}-{M*r+2} 行，第 {M*c}-{M*c+2} 列）"


def describe(index, aug):
    pas, r, c, d, half = (int(x) for x in decode_action(jnp.int32(index), PAD))
    if pas:
        return "不动"
    return f"第 {r:>2} 行第 {c:>2} 列（{int(aug[0, r, c]):>3} 兵）往{DIRS[d]}，{'半兵' if half else '全兵'}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", help="an online game log (default: the newest)")
    ap.add_argument("--tick", type=int, default=100)
    ap.add_argument("--model", default=str(BC_MODEL))
    a = ap.parse_args()
    log_path = Path(a.log) if a.log else max((ROOT / "checkpoints/logs/online").glob("game_*.pkl"))
    log = pickle.load(open(log_path, "rb"))
    t = min(a.tick, len(log) - 1)
    h, w = log[t]["map_size"]

    print("=" * 100)
    print("第 0 步：加载网络。.eqx 里只有数字，先按配置搭出空网络，再把数字填进去")
    agent = Agent.load(a.model, str(CONFIG))
    net = agent.network
    print(f"  共 {n_params(net):,} 个参数，分布：")
    print(f"    切块后的压缩矩阵（342 → 448）   {n_params(net.embedder):>12,}")
    print(f"    对手趋势编码器（512 步 → 448）   {n_params(net.temporal_encoder):>12,}")
    print(f"    胜负 token + 位置编码            {n_params((net.value_token, net.pos_encoding)):>12,}")
    for i, lay in enumerate(net.transformer_layers):
        print(f"    第 {i+1} 层自注意力                  {n_params(lay):>12,}")
    print(f"    走法头（448 → 81）               {n_params(net.policy_head):>12,}")
    print(f"    胜负头（448 → 128 档）           {n_params(net.value_head):>12,}")

    print("=" * 100)
    print(f"第 1 步：局面。{log_path.name} 第 {t} 步（地图 {h}×{w}），bot 当时看到的：")
    print("  +n 自己的兵，xn 敌人的兵，G 王，cn 中立塔，## 山，· 雾，. 空地")
    raw = log[t]["obs_arr"]
    print(f"  服务器给的原始画面整理成 {raw.shape}：14 层 × 24 × 24")

    # memory: rebuild it from tick 0, the same way training, the play window and the online bot do
    mem = agent.init_obs_state_fn(PAD, PAD)
    for e in log[:t + 1]:
        aug, mem = agent.augment_fn(jnp.asarray(e["obs_arr"]), mem)
    aug = np.asarray(aug)
    assert np.allclose(aug, log[t]["obs_augmented"]), "rebuilt input differs from the logged one"
    print(board(aug, h, w))

    print("=" * 100)
    print(f"第 2 步：加上记忆，变成网络的输入 {aug.shape} = 38 层 × 24 × 24 = {aug.size:,} 个数")
    print("  （从第 0 步开始逐步更新记忆重建，和日志里 bot 当时的输入逐个数字一致）")
    print("  每层是同一种信息的一张地图表。几个例子：")
    print("\n  第 10 层：是不是自己的格子（1 = 是）")
    print(layer(aug[10], h, w, "{:>3.0f}"))
    print("\n  第 20 层：每格最后一次看到的敌兵数（记忆，雾里也保留）")
    print(layer(aug[20], h, w))
    print("\n  第 24 层：自己的兵这一步比上一步变化了多少（最近 7 步各一层，24–30）")
    print(layer(aug[24], h, w))
    print(f"\n  第 15 层：回合内位置，整张表都是同一个数 {aug[15, 0, 0]:.2f}（= {int(aug[14, 0, 0]) % 50}/50）")

    print("=" * 100)
    print("第 3 步：缩放。兵数除以 50 等，让各层的数大小差不多（类似 scikit-learn 的 StandardScaler）")
    x = normalize_observations(jnp.asarray(aug))
    print(f"  例：第 0 层最大的数 {aug[0].max():.0f} → {float(x[0].max()):.2f}")

    print("=" * 100)
    gp = PAD // M
    patches = x.reshape(38, gp, M, gp, M).transpose(1, 3, 0, 2, 4).reshape(gp * gp, -1)
    g = np.argwhere(aug[6] * aug[10] > 0)[0]
    gpatch = (g[0] // M) * gp + g[1] // M
    print(f"第 4 步：切块。24×24 切成 {gp}×{gp} = {gp*gp} 块，每块 3×3 格 × 38 层 = {patches.shape[1]} 个数 → {patches.shape}")
    print(f"  bot 的王在第 {g[0]} 行第 {g[1]} 列，属于块 {gpatch}")

    print("=" * 100)
    nb = _to_bf16(net)  # the network computes in bfloat16, as in training
    tok = jax.vmap(nb.embedder)(patches.astype(jnp.bfloat16))
    print(f"第 5 步：每块乘一个 342×448 的矩阵，压成 448 个数（一个 token）→ {tok.shape}")
    print(f"  块 {gpatch} 的 448 个数，前 8 个：{np.round(np.asarray(tok[gpatch, :8], np.float32), 2)}")
    print("  这 448 个数分别代表什么没人规定，是训练时为了猜对 MT 的走法调出来的")

    temporal = jnp.asarray(log[t]["temporal"]).astype(jnp.bfloat16)
    ttok = nb.temporal_encoder(temporal) + nb.temporal_type_embed
    seq = jnp.concatenate([nb.value_token, ttok, tok], axis=0) + nb.pos_encoding
    print(f"  再加 1 个胜负 token、2 个对手趋势 token（由对手最近 512 步的总兵力、领地压成），")
    print(f"  每个 token 加上位置编码（告诉网络这块在哪）→ {seq.shape}")

    print("=" * 100)
    print("第 6 步：7 层自注意力。每层里每个 token 看一遍其他所有 token，决定参考谁，再更新自己的 448 个数")
    weights = None
    for i, lay in enumerate(nb.transformer_layers):
        if i == len(nb.transformer_layers) - 1:  # attention weights of the last layer, to show who looks at whom
            z = jax.vmap(lay.norm1)(seq)
            att = lay.attn
            q = jax.vmap(att.q_proj)(z).reshape(-1, att.n_head, att.head_dim).transpose(1, 0, 2)
            k = jax.vmap(att.k_proj)(z).reshape(-1, att.n_head, att.head_dim).transpose(1, 0, 2)
            weights = jax.nn.softmax((q @ k.transpose(0, 2, 1)).astype(jnp.float32) / att.head_dim ** 0.5, -1).mean(0)
        seq = lay(seq)
        print(f"  第 {i+1} 层后 {seq.shape}")
    seq = jax.vmap(nb.norm_out)(seq)

    print("=" * 100)
    print("第 7 步：两个输出头")
    bins = jax.nn.softmax(nb.value_head(seq[0]).astype(jnp.float32))
    value = float((bins * net.bin_centers).sum())
    print(f"  胜负头：胜负 token 的 448 个数 → 128 档概率 → 赢面估计 {value:+.2f}"
          f"（-1 必输，+1 必赢；下棋时没用到，强化学习会用）")
    patch_logits = jax.vmap(nb.policy_head)(seq[3:]).astype(jnp.float32)
    logits = patch_logits.reshape(gp, gp, 9, M, M).transpose(2, 0, 3, 1, 4).reshape(9, PAD, PAD)
    print(f"  走法头：每个地图 token 的 448 个数 → 81 个打分（3×3 格 × 9 种：4 方向 × 全/半兵 + 不动）→ {patch_logits.shape}")
    logits = (logits + prepare_action_mask(jnp.asarray(log[t]["mask"]), PAD)).reshape(-1)
    print(f"  拼回地图后共 {logits.size:,} 个打分；不合法的走法（撞山、兵不够）加上 -10 亿，等于禁用")
    ref = net._forward(jnp.asarray(aug), jnp.asarray(log[t]["mask"]), jnp.asarray(log[t]["temporal"]))[0]
    legal = np.asarray(ref) > -1e8
    print(f"  核对：与网络自带的一次算完的结果，合法走法打分最大相差 {np.abs(np.asarray(logits) - np.asarray(ref))[legal].max():.4f}")

    print("=" * 100)
    print("第 8 步：打分 → 概率（softmax，和 scikit-learn 的 predict_proba 一样），取前 8 名")
    prob = np.asarray(jax.nn.softmax(ref))
    p_pass = prob[8 * GC:].sum()
    for rank, i in enumerate(np.argsort(-prob[:8 * GC])[:8]):
        print(f"  {rank+1}. {prob[i]:6.1%}  {describe(i, aug)}")
    print(f"     {p_pass:6.1%}  不动（576 个槽位合计）")
    print(f"  合法走法共 {int(legal[:8 * GC].sum())} 种")

    choice = int(select(ref, jnp.asarray(aug)))
    acted = np.asarray(log[t]["action"])
    print(f"\n  加推理规则后的选择：{describe(choice, aug)}")
    print(f"  bot 当时实际发出的：{'不动' if acted[0] else describe((acted[3] + 4 * acted[4]) * GC + acted[1] * PAD + acted[2], aug)}")

    print("=" * 100)
    top = int(np.argmax(prob[:8 * GC]))
    _, r, c, _, _ = (int(v) for v in decode_action(jnp.int32(top), PAD))
    me = 3 + (r // M) * gp + c // M
    print(f"附：最后一层里，第 1 名走法所在的{token_name(me)}最参考谁（8 个注意力头平均）")
    for j in np.argsort(-np.asarray(weights[me]))[:6]:
        print(f"  {float(weights[me, j]):5.1%}  {token_name(int(j))}")


if __name__ == "__main__":
    main()
