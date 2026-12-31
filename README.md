# BMSP ECG Arrhythmia Classification（中文审阅稿）

本项目基于 MIT-BIH Arrhythmia Database，实现心电信号预处理、R 峰检测、心拍分割、特征提取、机器学习分类和结果可视化。

> 本 README 当前为中文审阅稿；最终提交前需按课程要求转换为英文 PDF。

## 1. 环境

建议使用 Python 3.10+。

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. 下载数据

```bash
python download_data.py
```

数据将下载到 `data/mitdb/`。也可从 PhysioNet 手动下载：

https://physionet.org/content/mitdb/1.0.0/

## 3. 运行完整实验

```bash
python main.py
```

程序会输出：

- `results/metrics.json`：完整分类指标；
- `results/metrics_table.csv`：指标汇总表；
- `results/rpeak_detection.csv`：R 峰检测指标；
- `results/split_summary.json`：数据划分统计；
- `results/plots/`：预处理图、类别分布图和混淆矩阵。

## 4. 主要参数

```python
FS = 360
LOWCUT_HZ = 0.5
HIGHCUT_HZ = 40.0
BEFORE_R_SAMPLES = 99
AFTER_R_SAMPLES = 100
RANDOM_STATE = 42
```

## 5. 实验任务

1. 二分类：正常心拍 N 与异常心拍 S/V/F。
2. 四分类：N、S、V、F。

主实验采用 DS1 训练、DS2 测试的记录级独立划分，排除 102、104、107、217 四条含起搏搏动或特殊节律的记录。

## 6. 复现说明

所有随机种子固定为 42。标准化器只在训练集上拟合。不同依赖版本可能造成微小数值差异，复现时应记录 Python 与主要依赖版本。

## 7. 免责声明

本项目仅用于课程学习和科研方法练习，不用于临床诊断或治疗决策。
