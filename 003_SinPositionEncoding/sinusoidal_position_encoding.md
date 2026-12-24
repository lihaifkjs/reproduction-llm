# 正弦位置编码（Sinusoidal Positional Encoding）

## 目的
注意力本身不感知 token 顺序，位置编码把位置信息加入 token embedding。

## 公式
对位置 `pos` 和维度对 `i`（`i = 0, 1, ..., d_model/2 - 1`）：

- 偶数维：`PE(pos, 2i)   = sin(pos * freq_i)`
- 奇数维：`PE(pos, 2i+1) = cos(pos * freq_i)`
- 其中：`freq_i = 10000^(-2i/d_model)`

## 例子

取 `d_model=6`、位置 `pos=0..5`（仅用于示意），其中 `freq_j = 10000^(-2j/6)`，`j=0,1,2`。行是维度，列是位置：

| dim\pos | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| 0 | sin(0·freq0) | sin(1·freq0) | sin(2·freq0) | sin(3·freq0) | sin(4·freq0) | sin(5·freq0) |
| 1 | cos(0·freq0) | cos(1·freq0) | cos(2·freq0) | cos(3·freq0) | cos(4·freq0) | cos(5·freq0) |
| 2 | sin(0·freq1) | sin(1·freq1) | sin(2·freq1) | sin(3·freq1) | sin(4·freq1) | sin(5·freq1) |
| 3 | cos(0·freq1) | cos(1·freq1) | cos(2·freq1) | cos(3·freq1) | cos(4·freq1) | cos(5·freq1) |
| 4 | sin(0·freq2) | sin(1·freq2) | sin(2·freq2) | sin(3·freq2) | sin(4·freq2) | sin(5·freq2) |
| 5 | cos(0·freq2) | cos(1·freq2) | cos(2·freq2) | cos(3·freq2) | cos(4·freq2) | cos(5·freq2) |

$freq_f = 10000^{-2f/d_{model}},\quad f = 0, 1, \dots, d_{model}/2 - 1$

freq图像如下：（随着维度变高而变小）
![freq 随维度变化](freq_curve.png)

## 好处
- 相对位置关系有固定的数学表示 R(k)，模型其他参数只需学习如何利用它，无需同时学习位置编码本身，理论上可降低学习负担。
- 可以外推，1k的max_len可以变10k，具备外推潜力。
- freq低维（高频）对位置变化敏感，适合区分相邻位置；高维（低频）变化缓慢，适合编码远距离或全局位置。模型是否利用这些频率取决于学到的注意力权重。

## 相对位置计算推导

$$
\begin{aligned}
PE(p+k,i)
&=\begin{bmatrix}\sin((p+k)f_i)\\ \cos((p+k)f_i)\end{bmatrix}\\
&=\begin{bmatrix}
\sin(pf_i)\cos(kf_i)+\cos(pf_i)\sin(kf_i)\\
\cos(pf_i)\cos(kf_i)-\sin(pf_i)\sin(kf_i)
\end{bmatrix}\\
&=\begin{bmatrix}
\cos(kf_i) & \sin(kf_i)\\
-\sin(kf_i) & \cos(kf_i)
\end{bmatrix}
\begin{bmatrix}\sin(pf_i)\\ \cos(pf_i)\end{bmatrix}\\
&=R(kf_i)\,PE(p,i)
\end{aligned}
$$
即 PE[p+k] = R(k)·PE[p]，变换矩阵 R(k) 只依赖相对偏移 k，与绝对位置 p 无关。这说明模型可以通过线性变换利用相对位置信息。

## 效果
![结果](compare_001_base_vs_003.png)


| method\metrics | loss | loss提升率 | ppl | ppl提升率 | acc | acc提升率 |
|---|---|---|---|---|---|---|
| 绝对位置编码 | 4.8439 | - | 126.96 | - | 0.247 | - |
| sinPosition | 4.6259 | 4.50% | 102.09 | 19.59% | 0.270 | 9.31% |

注：均为 step 2107 的验证集指标（val_loss / ppl / val_acc），提升率相对绝对位置编码计算。