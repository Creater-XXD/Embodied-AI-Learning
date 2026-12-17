# Week 1 · Lesson 3｜PyTorch 张量形状与批量矩阵乘法

这节课从一个问题开始：明明取的是第一列，为什么 `feature_weights[:, 0]` 的形状是 `(3,)`？理解这个变化后，就能判断点积、逐元素乘法和批量矩阵乘法分别会得到什么结果。

以下 Python 代码块可以按顺序运行。每次计算前，先预测输出形状，再用断言验证。

## 1. 用 torch.testing.assert_close 验证计算结果

假设两行分别代表两个样本，每个样本有三个特征。希望第一行乘以 1，第二行乘以 1.5。这里补了一组能复现课堂输出的输入。

```python
import torch

offset_state = torch.tensor([[0., 5., 8.], [6., 11., 14.]])
sample_gain = torch.tensor([1., 1.5])
sample_gain_column = sample_gain.unsqueeze(1)  # (2,) → (2, 1)
scaled_state = offset_state * sample_gain_column

assert offset_state.shape == (2, 3)
assert sample_gain_column.shape == (2, 1)
assert scaled_state.shape == (2, 3)
torch.testing.assert_close(
    scaled_state, torch.tensor([[0., 5., 8.], [9., 16.5, 21.]])
)
print(scaled_state.tolist())  # [[0.0, 5.0, 8.0], [9.0, 16.5, 21.0]]
```

**为什么要加一维？** 广播从最右边对齐。`(2,)` 的 2 会对上 `(2, 3)` 的 3，无法匹配。改成 `(2, 1)` 后，行数对齐，每行的一个系数会作用于该行的三个特征。

`torch.testing.assert_close(actual, expected)` 通过时返回 `None`，失败时抛出 `AssertionError`。它默认还会检查形状、数据类型、设备和布局。对于有限浮点数，每个元素都要满足

```text
abs(actual - expected) <= atol + rtol * abs(expected)
```

- `atol` 是绝对容差。当预期值为 0 时，允许的误差完全由它决定。
- `rtol` 是相对容差。预期值的绝对值越大，允许的绝对误差越大。
- 默认容差取决于数据类型。手动设置时要同时指定两者，均设为 0 就要求数值完全相等。

```python
a = torch.tensor([1.000001])
b = torch.tensor([1.000000])
assert not torch.equal(a, b)
torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-8)
```

## 2. 取一列时，哪一维消失了？

```python
feature_weights = torch.tensor([[1., 0.], [2., 1.], [-1., 2.]])
x = scaled_state[0]         # 第一行，(3,)
w = feature_weights[:, 0]   # 第一列，(3,)
print(w.tolist())                       # [1.0, 2.0, -1.0]
print(feature_weights[:, 0:1].tolist()) # [[1.0], [2.0], [-1.0]]
```

在普通索引中，整数 `0` 固定一个位置，消去对应的轴。切片 `0:1` 取一个位置并保留该轴。`(3,)` 只有一维，已经没有行、列之分。

| 对形状为 (3, 2) 的 A 执行操作 | 输出形状 | 含义 |
|---|---|---|
| `A[0]` 或 `A[0, :]` | `(2,)` | 取第一行 |
| `A[0:1, :]` | `(1, 2)` | 保留行轴 |
| `A[:, 0]` | `(3,)` | 取第一列 |
| `A[:, 0:1]` 或 `A[:, [0]]` | `(3, 1)` | 保留列轴 |
| `A[:, -1:]` | `(3, 1)` | 保留最后一列 |
| `A[0, 0]` | `()` | 标量 |
| `A[0:1, 0:1]` | `(1, 1)` | 两个轴都保留 |

三维张量也遵循同样的基本索引规则。对形状为 `(2, 3, 4)` 的 T，`T[0, :, 0]` 得到 `(3,)`，而 `T[0:1, :, 0:1]` 得到 `(1, 3, 1)`。

### 形状为什么会影响乘法？

```python
print((x * w).tolist())   # [0.0, 10.0, -8.0]
print((x @ w).item())     # 2.0，点积得到标量

row = x.unsqueeze(0)      # (1, 3)
col = w.unsqueeze(1)      # (3, 1)
assert (row * col).shape == (3, 3)  # 广播后逐元素乘
assert (row @ col).shape == (1, 1)  # 矩阵乘法
torch.testing.assert_close(row @ col, torch.tensor([[2.]]))
```

聚合操作也可能降维。`scaled_state.sum(dim=1)` 得到 `(2,)`，加上 `keepdim=True` 就得到 `(2, 1)`。`mean` 和 `argmax` 也支持这个参数。需要删除大小为 1 的轴时，可以用 `squeeze(dim)` 指定要删除的轴。

## 3. 用 torch.stack 重新组合各列

`torch.stack(tensors, dim=0)` 要求所有输入形状相同。预测结果时，把输入张量的数量插入原形状的第 `dim` 个位置。

```python
w1 = feature_weights[:, 0]
w2 = feature_weights[:, 1]
by_row = torch.stack([w1, w2], dim=0)
by_col = torch.stack([w1, w2], dim=1)

print(by_row.tolist())  # [[1.0, 2.0, -1.0], [0.0, 1.0, 2.0]]
print(by_col.tolist())  # [[1.0, 0.0], [2.0, 1.0], [-1.0, 2.0]]
torch.testing.assert_close(by_col, feature_weights)
```

**怎样判断 dim 选对了？** 沿新增的轴取索引 0，应该能取回第一个输入。这里 `by_row[0]` 和 `by_col[:, 0]` 都能取回 `w1`。

| 4 个形状均为 (2, 3) 的张量 | 输出形状 |
|---|---|
| `torch.stack(ts, dim=0)` | `(4, 2, 3)` |
| `torch.stack(ts, dim=1)` | `(2, 4, 3)` |
| `torch.stack(ts, dim=2)` 或 `dim=-1` | `(2, 3, 4)` |
| `torch.cat(ts, dim=0)` | `(8, 3)` |
| `torch.cat(ts, dim=1)` | `(2, 12)` |

`cat` 沿已有的轴拼接，其他轴大小必须一致。`stack` 可以拆成先加轴再拼接的两步。

```python
joined = torch.cat([w1.unsqueeze(1), w2.unsqueeze(1)], dim=1)
torch.testing.assert_close(joined, by_col)
```

例如，把 8 张形状为 `(3, 224, 224)` 的图片沿 `dim=0` 堆叠，就得到一个形状为 `(8, 3, 224, 224)` 的批次。

## 4. 用 torch.bmm 让每个样本与自己的权重相乘

`torch.bmm(A, B)` 要求两个输入都是三维，批次大小相同，且左矩阵的列数等于右矩阵的行数。它不支持广播。

```text
(B, N, M) @ (B, M, P) → (B, N, P)
第 i 组的计算为 C[i] = A[i] @ B[i]
```

给两个样本分别配上第一列和第二列权重。每组都要做一次点积，所以把样本变成行向量，把权重变成列向量。

```python
X = scaled_state.unsqueeze(1)  # (2, 1, 3)
W = by_row.unsqueeze(2)        # (2, 3, 1)
C = torch.bmm(X, W)            # (2, 1, 1)
scores = C.squeeze(-1).squeeze(-1)
assert scores.shape == (2,)
torch.testing.assert_close(scores, torch.tensor([2., 58.5]))

# 用逐组矩阵乘法和逐元素乘法分别验证
reference = torch.stack([X[i] @ W[i] for i in range(X.size(0))])
torch.testing.assert_close(C, reference)
torch.testing.assert_close(scores, (scaled_state * by_row).sum(dim=1))
```

- 样本 0 得到 `0×1 + 5×2 + 8×(-1) = 2`。
- 样本 1 得到 `9×0 + 16.5×1 + 21×2 = 58.5`。

这里两次指定 `squeeze(-1)`，只删除末尾两个轴。如果直接调用 `squeeze()`，当批次只有一个样本时，批次轴也会消失。

### 怎样选择乘法？

| 操作 | 用途 | 形状示例 |
|---|---|---|
| `*` | 逐元素乘，支持广播 | `(2, 3) * (2, 1) → (2, 3)` |
| `torch.dot` | 两个等长一维向量的点积 | `(3,) · (3,) → ()` |
| `torch.mm` | 两个二维矩阵相乘 | `(2, 3) @ (3, 4) → (2, 4)` |
| `torch.bmm` | 两批三维输入逐组相乘 | `(2, 3, 4) @ (2, 4, 5) → (2, 3, 5)` |
| `torch.matmul` 或 `@` | 通用矩阵乘法，批次维可广播 | `(2, 3, 4) @ (1, 4, 5) → (2, 3, 5)` |

### 应用：计算注意力中的点积分数

```python
Q = torch.randn(32, 10, 64)
K = torch.randn(32, 10, 64)
raw_scores = torch.bmm(Q, K.transpose(1, 2))
assert raw_scores.shape == (32, 10, 10)
```

每个样本有 10 个 token，每个 token 有 64 个特征。转置后，两个矩阵沿 64 个特征做点积。输出中的 `raw_scores[b, i, j]` 表示第 b 个样本中，第 i 个查询与第 j 个键的点积。这里还没有做缩放和 softmax。

## 课后自测

如果把前面的逐组点积改成 `scaled_state @ feature_weights`，会得到几个分数？

<details>
<summary>查看答案与验证代码</summary>

得到 4 个分数。每个样本都会与两列权重分别相乘。前面逐组计算得到的两个分数恰好在结果矩阵的主对角线上。

```python
all_scores = scaled_state @ feature_weights
print(all_scores.tolist())  # [[2.0, 21.0], [21.0, 58.5]]
torch.testing.assert_close(all_scores.diagonal(), scores)
```

</details>
