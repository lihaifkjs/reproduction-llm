# 无位置编码（No Position Encoding）

## 目的
检验位置编码对 decoder-only Transformer 语言模型训练效果的影响。模型只使用 token embedding，不注入任何显式位置信息。

## 实现
`NoPositionEncodingModel` 继承 `001_base` 的 `NaiveTransformerModel`，将 `pos_enc` 替换为 `nn.Identity()`，其余模型结构、训练数据和训练配置均与 `001_base` 保持一致。

## 说明
自注意力本身不带位置概念。去掉位置编码后，模型无法直接区分相同 token 出现在不同位置的情况，只能依赖 token 内容和因果掩码的可见范围来拟合序列。理论上，显式位置信息有助于建模词序；但本实验用于检验在当前小规模训练设置下，位置编码带来的实际收益。

## 效果
![结果](compare_001_base_vs_002.png)

| method\metrics | loss | loss提升率 | ppl | ppl提升率 | acc | acc提升率 |
|---|---|---|---|---|---|---|
| 绝对位置编码 | 4.8439 | - | 126.96 | - | 0.247 | - |
| NoPositionEncoding | 4.4615 | 7.89% | 86.61 | 31.78% | 0.285 | 15.38% |

注：均为 step 2107 的验证集指标（val_loss / ppl / val_acc），提升率相对绝对位置编码计算。本实验中移除位置编码后，验证集 loss、ppl 和 acc 均更好；该结论仅基于当前单次训练配置。

## 为什么NoPosition更好？
猜测：https://arxiv.org/abs/2203.16634 模型能从因果掩码中学到位置信息
