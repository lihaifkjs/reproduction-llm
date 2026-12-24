# 多查询注意力（Multi-Query Attention, MQA）

## 目的
验证所有 query 头共享 1 组 K/V 时，能否进一步压缩 KV cache 和投影参数，并观察对训练效果的影响。MQA 保留 12 个 query 头，但只有 1 个 K 头和 1 个 V 头。

## 实现
`MQAAttention` 继承 `001_base` 的 `Attention`，把 K/V 投影的输出维度改为 `head_dim`；前向时对 K/V 做 `repeat_interleave(12, dim=1)` 后再执行 causal self-attention。其余模型结构、训练数据和训练配置与 `001_base` 一致。

## 效果
![结果](compare_001_base_vs_007.png)

| method\metrics | loss | loss提升率 | ppl | ppl提升率 | acc | acc提升率 |
|---|---|---|---|---|---|---|
| 001_base | 4.8439 | - | 126.96 | - | 0.247 | - |
| MQA | 4.5623 | 5.81% | 95.81 | 24.54% | 0.277 | 12.15% |

注：均为 step 2107 的验证集指标（val_loss / ppl / val_acc），提升率相对 `001_base` 计算。007 日志曾在 step 300 处 resume 一次。
