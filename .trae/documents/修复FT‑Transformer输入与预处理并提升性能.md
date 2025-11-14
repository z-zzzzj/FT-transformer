## 问题确认
- 模型未有效使用类别特征：当前配置仅在最近版本中加入 `Destination Port`，早期版本缺失导致Transformer退化为MLP。现状可在 `config.py:7-9` 和 `config.py:10-25` 查看。
- 预处理全表清洗导致卡顿：全表 `replace`/`dropna` 出现在 `preprocessor.py:20-23` 与 `preprocessor.py:39-49`，对约280万行数据成本过高。
- 未知类别处理不安全：`transform` 将未知类别置为 `-1` 并删行，见 `preprocessor.py:61-66`，这既丢数据也会导致Embedding索引非法。
- 训练脚本接口对齐：当前 `main_train.py` 已按三元返回签名使用，见 `main_train.py:44-46`；`numpy` 已正确导入，见 `main_train.py:1`。

## 修改方案
- 配置与特征
  - 保持 `Destination Port` 为类别列，确保不在数值列中重复，当前已满足，见 `config.py:7-25`。
  - 后续可引入端口分箱（知名端口/其他）以降低类别数，但本次先按文档保持简化方案。

- 预处理器重构（仅学习→仅应用，避免全表清洗）
  - fit：只学习编码与缩放参数，不改原表。
    - 类别：对每个类别列用 `LabelEncoder` 拟合非空字符串；记录 cardinality。
    - 数值：仅在数值列内将 `inf/-inf` 置为 `NaN`，用列中位数填充，再拟合 `StandardScaler`。
  - transform：按已学习参数转换，避免全表 `dropna`，仅针对需清理列做处理。
    - 标签：`y = (Label != BENIGN)`。
    - 类别：自定义安全映射，未知值映射到 `UNK` 索引（为每列 `len(classes)`），不删除样本。
    - 数值：在数值列内处理 `inf/-inf`→`NaN` 并用拟合时的中位数或0填充，再用拟合好的 `StandardScaler.transform`。
    - 返回 `(x_categorical, x_numerical, y)`，保持与 `main_train.py` 解包一致。

- 模型参数填充
  - `categories` 设置为每个类别列的 `(len(classes) + 1)` 以包含 `UNK`；在 `main_train.py` 用 `preprocessor.categories` 更新，见 `main_train.py:47`。
  - `num_continuous = len(config.NUMERICAL_COLS)` 保持，见 `main_train.py:48`。

- 安全与性能
  - 避免全表 `dropna`，只在受影响列做矫正；保证索引对齐，不再因删行破坏 `y`。
  - 使用向量化替代 `apply`：类别映射通过字典与 `Series.map` 完成，显著减少Python层开销。
  - 如内存仍吃紧，可在 `data_loader.load_data` 中支持分批读取与按列类型读取，但本次不改接口。

## 代码级改动点（概要）
- `preprocessor.py`
  - 修改 `fit(df)`：构建 `label_encoders`、`categories = [len(le.classes_) + 1]`，拟合 `scaler` 前仅清理数值列并中位数填充。
  - 修改 `transform(df)`：
    - 类别列：构建 `{class: idx}` 映射并添加 `UNK`；`Series.map(dict).fillna(unk_idx)` 得到整数索引矩阵。
    - 数值列：仅列内处理 `inf/-inf/NaN`，用拟合时统计或0填充，再 `scaler.transform`。
    - 返回三元组并保持样本数不变。
- `main_train.py`
  - 保持现有三元解包与 `categories/num_continuous` 更新；新增一行日志打印 `categories` 以便核验。

## 验证方案
- 运行 `main_train.py`：
  - 观察日志：数据加载、类别计数、训练/评估指标；确认不再出现 `KeyboardInterrupt` 与长时间阻塞在预处理环节。
  - 快速抽样测试：用 `df.sample(20000, random_state=42)` 走完整流程，确认 `transform` 输出形状与类型符合 `dataset.py` 要求。
- 指标检查：记录每轮 `loss/accuracy/f1`，确认能达到合理收敛；最佳模型按 `f1` 保存，见 `main_train.py:72-75`。

## 风险与兼容
- 大类别空间的Embedding显存：如 `Destination Port` 唯一值过多，建议下一步做端口分箱以控制 `categories`。
- 未知类别统一到 `UNK` 会略损失信息，但避免训练时崩溃与样本丢失。

## 后续优化（可选）
- 端口分箱与多类别列扩展（如 `Protocol` 若在数据中提供）。
- `DataLoader` 优化：`pin_memory=True`、更小 `batch_size` 以匹配显存。
- 读入阶段类型提示与列裁剪，仅保留 `CATEGORICAL_COLS + NUMERICAL_COLS + LABEL_COL` 以减小内存。