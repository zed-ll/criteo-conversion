# 实验产物目录说明

此目录只在真实运行后产生内容，初始状态不应有任何指标文件。

建议按 test_day 保存：

- lr/test_day=22/：LR bundle、校准后的预测和 metrics.json；
- deepfm/test_day=22/：checkpoint、预测和 metrics.json；
- reports/test_day=22/：由 report.py 汇总的 Markdown。

这些数字均为离线转化预测实验记录；不能写成线上 ROI 或 A/B 实验结果。
