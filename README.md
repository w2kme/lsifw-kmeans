# LS_IFW_KMeans 功能说明文档
Log-Smoothed Inverse Frequency Weighting K-Means clustering, scikit-learn compatible; 

**Author: LiZhenxian ;** 

**Email :w2kme@163.com;**



> **Log-Smoothed Inverse Frequency Weighting K-Means**（对数平滑逆频率加权 K-Means）用户使用指南

| 项目 | 说明                                          |
| ---- | --------------------------------------------- |
| 模块 | `lib/ls_ifw_kmeans.py`                        |
| 类名 | `LS_IFW_KMeans`                               |
| 导入 | `from lib.ls_ifw_kmeans import LS_IFW_KMeans` |

---

## 1. 组件概述

`LS_IFW_KMeans` 是一个聚类分析组件，接收样本数据及各样本的分组信息，完成以下处理：

1. 特征标准化
2. 分组频率加权
3. K-Means 聚类

---

## 2. 适用场景

| 场景                                                 | 适用性                       |
| ---------------------------------------------------- | ---------------------------- |
| 各分组样本数量差异显著，需避免小样本组被大样本组稀释 | ✅ 适用                       |
| 各特征量纲不一致（如价格、长度、编号并存）           | ✅ 适用                       |
| 需对照比较加权与不加权两种聚类结果                   | ✅ 适用                       |
| 分类预测任务                                         | ❌ 不适用（本组件为聚类工具） |

---

## 3. 快速开始

### 3.1 导入组件

```python
from ls_ifw_kmeans import LS_IFW_KMeans
```

### 3.2 准备输入数据

- `X_raw`：样本特征矩阵，每行对应一个样本，**无需预先标准化**
- `y_freq`（或标签）：每个样本对应的分组信息，用于计算权重

### 3.3 训练并获取结果

```python
model = LS_IFW_KMeans(n_clusters=4)
model.fit(X_raw, y_freq)

labels  = model.labels_            # 每个样本所属的簇
weights = model.weights_           # 每个样本的权重
centers = model.cluster_centers_   # 各簇中心点
```

---

## 4. 参数说明

### 4.1 常用参数

| 参数           | 作用         | 建议取值                            |
| -------------- | ------------ | ----------------------------------- |
| `n_clusters`   | 簇的数量     | 常用 2~6                            |
| `use_ifw`      | 是否启用加权 | 默认 `True`；对照实验时设为 `False` |
| `random_state` | 随机种子     | 默认 42；复现结果时不要修改         |

### 4.2 其他参数

| 参数         | 默认值        | 修改条件                               |
| ------------ | ------------- | -------------------------------------- |
| `input_type` | `"auto"`      | 按数据情况选择频率、标签或权重输入方式 |
| `epsilon`    | 1e-6          | 一般无需修改                           |
| `use_scaler` | `True`        | 输入数据已完成标准化时设为 `False`     |
| `init`       | `"k-means++"` | 一般无需修改                           |
| `n_init`     | 10            | 一般无需修改                           |

---

## 5. 权重输入方式

### 5.1 输入频率

```python
model = LS_IFW_KMeans(n_clusters=4, input_type="freq")
model.fit(X_raw, y_freq)
```

适用于频率由外部计算、需自定义分母的场景。

### 5.2 输入标签

```python
model = LS_IFW_KMeans(n_clusters=4, input_type="label")
model.fit(X_raw, y_labels)
```

适用于每行对应一个独立样本的场景，组件内部自动计算频率。

### 5.3 输入权重

```python
model = LS_IFW_KMeans(n_clusters=4, input_type="weight")
model.fit(X_raw, w)
```

适用于权重由外部系统提供的场景。

> 💡 如无特殊要求，**推荐使用标签输入方式**（`input_type="label"`）。

---

## 6. 结果读取

| 输出项             | 属性                     |
| ------------------ | ------------------------ |
| 每个样本所属的簇   | `model.labels_`          |
| 每个样本的权重     | `model.weights_`         |
| 各簇中心点         | `model.cluster_centers_` |
| 加权后的特征矩阵   | `model.X_final_`         |
| 标准化后的特征矩阵 | `model.X_scaled_`        |

将簇标签写回原始数据：

```python
my_data["组别"] = model.labels_
```

---

## 7. 新样本预测

```python
new_labels = model.predict(X_new_raw, y_new_or_freq=new_freq)
```

- `X_new_raw`：新样本特征矩阵，每行一个样本，无需标准化
- `y_new_or_freq`：新样本的频率或标签，**需与训练时 `input_type` 保持一致**

> 若新样本的分组未在训练集中出现，可用训练集中最稀有的频率作为默认值。

---

## 8. 加权版与普通版对照

```python
m_ifw   = LS_IFW_KMeans(n_clusters=4, use_ifw=True).fit(X_raw, y_freq)
m_plain = LS_IFW_KMeans(n_clusters=4, use_ifw=False).fit(X_raw, None)

print("加权版各组样本数：", np.bincount(m_ifw.labels_))
print("普通版各组样本数：", np.bincount(m_plain.labels_))
```

当 `use_ifw=False` 时，组件退化为标准 K-Means。

---

## 9. 常见问题

| 问题                         | 说明                                                         |
| ---------------------------- | ------------------------------------------------------------ |
| 是否需要预先标准化           | 不需要，组件默认执行标准化；若数据已标准化，设 `use_scaler=False` |
| `input_type` 如何选择        | 默认使用 `"label"`；需自定义分母时使用 `"freq"`              |
| `n_clusters` 如何选择        | 建议在 2、3、4、5 中试选，以业务解释性为准                   |
| 同一分组内样本权重是否相同   | 是。权重由分组频率决定，同组频率相同                         |
| 加权版与普通版结果差异不明显 | 表明数据分组间样本数差异不显著                               |
| 结果是否可复现               | `random_state` 不变（默认 42）时结果完全一致                 |
| 是否支持大规模数据           | 数十万样本内可正常使用，更大规模建议先降采样                 |
| 报错"长度不一致"             | 检查 `y_freq`/`y_labels` 长度是否等于 `X_raw` 行数           |
| `predict` 报错               | 检查新样本列数与训练时完全一致（含顺序）                     |

---

## 10. 快速参考

```python
from ls_ifw_kmeans import LS_IFW_KMeans

# 训练（默认方式）
model = LS_IFW_KMeans(n_clusters=4).fit(X_raw, y_labels)

# 训练（自定义频率）
model = LS_IFW_KMeans(n_clusters=4, input_type="freq").fit(X_raw, y_freq)

# 训练（普通版对照）
model = LS_IFW_KMeans(n_clusters=4, use_ifw=False).fit(X_raw, None)

# 获取结果
labels  = model.labels_
weights = model.weights_
centers = model.cluster_centers_

# 预测新样本
new_labels = model.predict(X_new_raw, y_new_or_freq=new_freq)
```


