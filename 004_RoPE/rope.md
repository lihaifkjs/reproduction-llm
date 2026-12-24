# RoPE（Rotary Position Embedding）

## 原理

加性正弦位置编码的注意力分数展开为：

$$
(c_i + PE[i]) \cdot (c_j + PE[j])
= c_i \cdot c_j + c_i \cdot PE[j] + PE[i] \cdot c_j + PE[i] \cdot PE[j]
$$

- $c_i \cdot c_j$：内容注意力
- $PE[i] \cdot PE[j]$：相对位置项
- 两个交叉项 $c_i \cdot PE[j]$、$PE[i] \cdot c_j$：内容与位置的交互，会混入绝对位置

RoPE 不把位置编码加到 embedding 上，而是对 Q/K 施加位置相关的旋转：

$$
q = c_i R(i), \qquad k = c_j R(j)
$$

由于旋转矩阵满足 $R(a)R(b)^T = R(a-b)$：

$$
q k^T
= c_i R(i) R(j)^T c_j^T
= c_i R((i-j) \cdot freq) c_j^T
$$

因此注意力分数只依赖相对偏移 $i-j$，不混入绝对位置。

其中 $R(\theta)$ 为旋转矩阵，$freq$ 为各维度对对应的频率。

## 效果
### 与绝对位置对比
![rope效果 vs 绝对位置编码](compare_001_base_vs_004_rope.png)


| method\metrics | loss | loss提升率 | ppl | ppl提升率 | acc | acc提升率 |
|---|---|---|---|---|---|---|
| 绝对位置编码 | 4.8439 | - | 126.96 | - | 0.247 | - |
| RoPE | 4.2182 | 12.92% | 67.91 | 46.51% | 0.304 | 23.08% |

注：均为 step 2107 的验证集指标（val_loss / ppl / val_acc），提升率相对绝对位置编码计算。

### 与 003_sin 对比

![RoPE vs 正弦位置编码](compare_003_sin_vs_004_rope.png)

| method\metrics | loss | loss提升率 | ppl | ppl提升率 | acc | acc提升率 |
|---|---|---|---|---|---|---|
| 正弦位置编码 | 4.6259 | - | 102.09 | - | 0.270 | - |
| RoPE | 4.2182 | 8.81% | 67.91 | 33.48% | 0.304 | 12.59% |

注：均为 step 2107 的验证集指标（val_loss / ppl / val_acc），提升率相对正弦位置编码计算。

