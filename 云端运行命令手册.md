# 云端运行命令手册

这份文档把你之后最常用的命令集中放在一起，按实际执行顺序整理，减少来回翻文档和临时拼命令的时间。

默认前提：

- 项目目录：`/root/brainscan`
- Conda 环境：`adaptive-routing`
- 数据盘：`/data`
- 统一数据根目录：`/data/brainscan`
- 云端正式本地模型：`Qwen/Qwen2.5-7B-Instruct`

## 1. 每次登录后先执行

```bash
cd /root/brainscan
mkdir -p /data/brainscan
export ADAPTIVE_ROUTING_DATA_ROOT=/data/brainscan
```

作用：

- 进入项目目录
- 确保数据盘工作目录存在
- 让模型缓存、数据集缓存、实验输出都默认写到数据盘

默认写入位置：

- 模型和数据集缓存：`/data/brainscan/hf-cache`
- prepared dataset：`/data/brainscan/outputs/formal_prepared`
- sweep 输出：`/data/brainscan/outputs/formal_sweeps`
- formal run 输出：`/data/brainscan/outputs/formal_runs`
- Matplotlib 缓存：`/data/brainscan/matplotlib`

## 2. 无卡开机时可做的检查

```bash
conda run -n adaptive-routing python scripts/self_check.py
```

作用：

- 做离线自检
- 验证项目核心代码、依赖和基础扫描逻辑是否正常
- 不会下载大模型

## 3. 有卡开机后先确认 GPU

```bash
nvidia-smi
```

作用：

- 确认实例已经成功挂上 GPU

```bash
conda run -n adaptive-routing python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no_cuda')"
```

作用：

- 确认 Python 里的 PyTorch 也能看到 CUDA

## 4. 有卡后先跑 smoke test

```bash
conda run -n adaptive-routing python scripts/prepare_formal_dataset.py \
  --config configs/formal_prepare_qwen7b_gsm8k.json \
  --data-root /data/brainscan \
  --device auto \
  --calibration-limit 16 \
  --test-limit 16 \
  --run-name gsm8k_smoke_test_qwen7b
```

作用：

- 小规模测试整条链路
- 检查模型下载、GSM8K 下载、自动判题、bundle 导出是否都正常
- 如果这一步出错，不建议直接上正式大任务

## 5. 正式生成 prepared dataset

```bash
conda run -n adaptive-routing python scripts/prepare_formal_dataset.py \
  --config configs/formal_prepare_qwen7b_gsm8k.json \
  --data-root /data/brainscan \
  --device auto \
  --run-name gsm8k_prepare_qwen7b_v1
```

作用：

- 用 7B 本地模型在 GSM8K 上完成正式判题
- 生成 calibration/test 两个 split 的 prepared bundle
- 这是后续 sweep 和 held-out test 的输入

核心产物位置：

- `/data/brainscan/outputs/formal_prepared/gsm8k_prepare_qwen7b_v1/prepared_dataset_bundle.json`

## 6. 在 calibration split 上做 sweep

```bash
conda run -n adaptive-routing python scripts/run_formal_sweep.py \
  --config configs/formal_sweep_qwen7b_gsm8k_calibration.json \
  --prepared-dataset /data/brainscan/outputs/formal_prepared/gsm8k_prepare_qwen7b_v1/prepared_dataset_bundle.json \
  --data-root /data/brainscan \
  --device auto \
  --run-name gsm8k_sweep_qwen7b_v1
```

作用：

- 在 calibration split 上搜索更合适的扫描参数
- 对比不同 `scan_tokens`、`layer_window` 和几何指标
- 用来决定后续正式 test 用哪组参数

核心产物位置：

- `/data/brainscan/outputs/formal_sweeps/gsm8k_sweep_qwen7b_v1/sweep_results.csv`
- `/data/brainscan/outputs/formal_sweeps/gsm8k_sweep_qwen7b_v1/sweep_summary.json`

## 7. 在 held-out test 上跑正式评估

```bash
conda run -n adaptive-routing python scripts/run_formal_experiment.py \
  --config configs/formal_experiment_qwen7b_gsm8k_test.json \
  --prepared-dataset /data/brainscan/outputs/formal_prepared/gsm8k_prepare_qwen7b_v1/prepared_dataset_bundle.json \
  --data-root /data/brainscan \
  --device auto \
  --run-name gsm8k_test_qwen7b_v1
```

作用：

- 在 test split 上做正式评估
- 产出 `GCS AUC`、`low_confidence AUC`、阈值准确率和直方图
- 这是论文或汇报里最关键的一组结果

核心产物位置：

- `/data/brainscan/outputs/formal_runs/gsm8k_test_qwen7b_v1/summary.json`
- `/data/brainscan/outputs/formal_runs/gsm8k_test_qwen7b_v1/probe_records.csv`
- `/data/brainscan/outputs/formal_runs/gsm8k_test_qwen7b_v1/gcs_histogram.png`

## 8. 如果模型和数据已经缓存好，做离线重跑

```bash
conda run -n adaptive-routing python scripts/run_formal_experiment.py \
  --config configs/formal_experiment_qwen7b_gsm8k_test.json \
  --prepared-dataset /data/brainscan/outputs/formal_prepared/gsm8k_prepare_qwen7b_v1/prepared_dataset_bundle.json \
  --data-root /data/brainscan \
  --device auto \
  --local-files-only \
  --run-name gsm8k_test_qwen7b_offline_v1
```

作用：

- 不再访问 Hugging Face 网络
- 只使用本地缓存重跑
- 适合结果复现和网络不稳定时使用

## 9. 只想快速确认单个 prompt 的扫描结果

```bash
conda run -n adaptive-routing python scripts/run_single_prompt.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --prompt "If 3 apples cost 6 dollars, how much do 5 apples cost?" \
  --data-root /data/brainscan \
  --device auto \
  --threshold 0.58
```

作用：

- 快速查看单个问题的早期扫描结果
- 检查 `gcs` 值和是否触发路由阈值
- 适合调试，不适合正式批量实验

## 10. 查看最近生成的结果目录

```bash
find /data/brainscan/outputs -maxdepth 3 -type f | sort
```

作用：

- 快速查看数据盘上已经生成了哪些实验产物

## 11. 切换成别的本地大模型时怎么改

如果你后面不用 `Qwen/Qwen2.5-7B-Instruct`，而想临时换成别的模型，可以在命令后面直接覆盖：

```bash
--model <你的模型名或本地模型路径>
```

例如：

```bash
conda run -n adaptive-routing python scripts/prepare_formal_dataset.py \
  --config configs/formal_prepare_qwen7b_gsm8k.json \
  --model meta-llama/Meta-Llama-3-8B-Instruct \
  --data-root /data/brainscan \
  --device auto \
  --run-name gsm8k_prepare_llama8b_v1
```

作用：

- 复用现有流程，不改代码，只换模型

## 12. 推荐执行顺序

正式上卡后，建议严格按下面顺序执行：

1. 执行第 1 节的环境准备命令
2. 执行第 3 节确认 GPU
3. 执行第 4 节 smoke test
4. smoke test 正常后，执行第 5 节生成正式 prepared dataset
5. 执行第 6 节做 calibration sweep
6. 执行第 7 节做 held-out test

## 13. 目前最重要的一点

正式云端实验不要再继续用 `Qwen/Qwen2.5-0.5B-Instruct` 的那套 `qwen05b` 配置做主结果。

现在更适合你后续正式跑的配置是：

- `configs/formal_prepare_qwen7b_gsm8k.json`
- `configs/formal_sweep_qwen7b_gsm8k_calibration.json`
- `configs/formal_experiment_qwen7b_gsm8k_test.json`
