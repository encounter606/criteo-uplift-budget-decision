# 原始数据获取

原始文件 `criteo-research-uplift-v2.1.csv.gz` 约 311 MB（311,422,618 字节），不随仓库分发。下载后放到 `data/raw/` 下。

- 官方说明：https://ailab.criteo.com/criteo-uplift-prediction-dataset/
- 文件页面：https://huggingface.co/datasets/criteo/criteo-uplift/blob/main/criteo-research-uplift-v2.1.csv.gz
- 直接下载：https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz
- 国内镜像：https://hf-mirror.com/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz
- 发布方 SHA-256：`2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc`

在项目根目录执行：

```powershell
& '.\scripts\download_criteo.ps1'
```

脚本先写入 `.part` 临时文件，SHA-256 校验通过后才改为正式文件名；已有文件哈希不符时停止，不自动覆盖。

完整读取后应得到 13,979,592 条记录（不含表头）、16 列，列顺序为 `f0`～`f11`、`treatment`、`conversion`、`visit`、`exposure`。后续分样脚本会在 `data/sample/` 与 `data/model_splits/` 下生成 SQLite 数据库，这些文件同样不纳入版本控制。

数据许可：CC BY-NC-SA 4.0。发布方做过匿名化、特征投影和非均匀抽样，分析结果仅代表公开基准样本。
