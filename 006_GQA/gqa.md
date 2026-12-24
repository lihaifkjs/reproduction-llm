# 分组查询注意力（Grouped-Query Attention, GQA）

## 目的
验证减少 K/V 头数是否能在降低 KV cache 和投影参数的同时保持训练效果。GQA 保留 12 个 query 头，但只使用 4 个 KV 头，每组 3 个 query 头共享同一组 K/V。

## 实现
`GQAAttention` 继承 `001_base` 的 `Attention`，把 K/V 投影的输出维度改为 `n_kv_heads * head_dim`；前向时对 K/V 做 `repeat_interleave(3, dim=1)` 后再执行 causal self-attention。其余模型结构、训练数据和训练配置与 `001_base` 一致。

## 效果
![结果](compare_001_base_vs_006.png)

| method\metrics | loss | loss提升率 | ppl | ppl提升率 | acc | acc提升率 |
|---|---|---|---|---|---|---|
| 001_base | 4.8439 | - | 126.96 | - | 0.247 | - |
| GQA (n_kv_heads=4) | 4.7343 | 2.26% | 113.78 | 10.38% | 0.258 | 4.45% |

注：均为 step 2107 的验证集指标（val_loss / ppl / val_acc），提升率相对 `001_base` 计算。
