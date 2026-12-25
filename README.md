# Audiobook Forge

在 macOS 上，把按集编号的 M4A 做成可导入 Apple 图书的分卷 M4B。每集对应一章，章首按裁后播放时长计算。检测使用局部解码的波形，裁切和合并直接复制 AAC 包，并逐包核对音频数据。

**先试听，再分卷。** 只有片头和片尾都找到可信的重复内容和静音切点时才裁切。任一侧证据不足就整集保留，在报告中说明原因。工具只读音源，所有结果写入独立目录。

## 准备音源

- 每集一个 M4A，内含一条 AAC 音轨。文件名以从 1 开始的连续集号开头，例如 `0001.m4a`、`第02集 归途.m4a`。允许分目录存放，整本书共用一套集号。
- 章节优先使用音源中的标题标签，缺失时使用去掉扩展名的文件名。只有集号时就显示集号。
- 每本书使用单独的输出目录。输入和输出目录不能相同或互相包含。更换书名或重新规划分卷时，建议换一个输出目录，避免把上一版的文件一起导入。

## 安装

在项目根目录操作。以下示例使用 Python 3.12、[uv](https://docs.astral.sh/uv/) 和 Homebrew。已有 FFmpeg、FFprobe 和 uv 时可跳过第一行。

```sh
brew install ffmpeg uv
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
ffprobe -version
ffmpeg -hide_banner -h bsf=trim 2>&1 | grep pkt_index
swift --version
```

裁切需要 FFmpeg 的 `trim` 位流过滤器支持 `pkt_index`，已在 FFmpeg 9.1 上验证。若上面查不到 `pkt_index`，先更新 FFmpeg。Apple 原生验收需要 Swift 和 macOS SDK，可通过 `xcode-select --install` 安装命令行工具。

可选的 [m4b-tool](https://github.com/sandreas/m4b-tool) 放在 `PATH` 中即可。符合条件的卷优先尝试 `--no-conversion`。需要处理音轨编辑列表、工具缺失或结果未通过验证时，改用 FFmpeg 流复制。

## 从试听到成书

下面的命令在同一个终端依次运行。将 `INPUT` 改为你的音源目录。默认书名取目录名，作者和演播者可在 `preview` 和 `merge` 时分别用 `--author`、`--narrator` 指定。未知信息留空。

### 1. 生成试听

```sh
INPUT="$HOME/Audiobooks/示例书名"
OUTPUT="${INPUT}-成品"
PY=.venv/bin/python
"$PY" forge.py preview -i "$INPUT" -o "$OUTPUT"
swift verify_apple.swift "$OUTPUT/preview/preview-results.json"
```

自动抽取前两集和全书不同位置的样本，至少 10 集，短书全选。检查 `preview/preview-report.md`，对照原件试听样本 M4A 的标题、首尾句和停顿。将 `preview/` 下的试听 M4B 拖入 Mac 图书 App，检查播放、章节跳转和衔接。样本带有内嵌 JPEG 封面时也检查封面。

试听 M4B 选用一对配置相同的相邻样本。没有合适的相邻样本时只含一章，此时可用 `--samples` 补充相邻集号再试。若正文被截断，先调整样本或检测窗口并重新试听。

### 2. 检测、裁切和质检

```sh
"$PY" forge.py detect -i "$INPUT" -o "$OUTPUT" &&
  "$PY" forge.py trim -i "$INPUT" -o "$OUTPUT" &&
  "$PY" audit_trim.py "$OUTPUT/manifests/trim-results.json" \
    --out "$OUTPUT/manifests/trim-audit.json"
```

`detect` 会扫描、完整解码并记录音源，生成 `manifests/manifest.json` 和 `manifests/detect-results.json`。全量扫描发现新的 AAC 配置变化时，会把切换点两侧的集加入检测样本。若试听时指定了额外样本、窗口或阈值，在 `detect` 时沿用这些参数。

检查 `trim-audit.json` 的 `summary.flagged`。有标记时先复核对应集的切点和声音。空对象表示质检未发现问题。`reports/exceptions.csv` 列出整集保留的原因，这些集仍会进入成品。

### 3. 确认分卷并验收

```sh
"$PY" forge.py merge -i "$INPUT" -o "$OUTPUT" --dry-run
```

核对集号和各卷时长。默认每卷目标为 50–100 集、12.5 小时，短书和不兼容的 AAC 配置可能产生较短的卷。每集始终完整归入一卷。

确认试听和质检通过后执行正式封装。若调整过分卷参数，正式命令也要带上相同参数。

```sh
"$PY" forge.py merge -i "$INPUT" -o "$OUTPUT" --confirmed &&
  swift verify_apple.swift --full "$OUTPUT/manifests/chapter-mapping.json"
```

检查 `reports/processing-report.md` 中的章节覆盖数、各卷验证结果和 Apple 验收输出。全部通过后，按 `manifests/chapter-mapping.json` 列出的卷号，将 `m4b/` 中本次生成的 M4B 拖入图书 App。命令行工具不会自动导入或移除试听文件。

## 常见问题

- **只想看检测结果？** 运行 `"$PY" forge.py detect -i "$INPUT" -o "$OUTPUT" --dry-run`。它会写入缓存、`manifests/detect-results.dry-run.json` 和 `reports/detection-dry-run-report.md`，不生成音频。正式裁切前仍需运行常规 `detect`。
- **发现缺号或重号？** 用 `scan` 单独检查。编号异常时查看 `manifests/manifest.json` 中的 `missing_ranges`、`duplicates` 和 `invalid`。修正音源目录后重新扫描。
- **有些集仍有片头片尾？** 对照检测报告中的匹配分数和原因。若不同阶段使用不同录音，可在 `preview` 和 `detect` 加上 `--samples`，传入实际存在的集号，用逗号分隔。运行 `"$PY" forge.py --help` 查看窗口、阈值、并发和分卷参数。
- **中途失败？** 用相同目录和参数重跑失败阶段。工具会复用校验通过的结果。修改音源或检测参数后，从检测和裁切重新开始。调整过接缝时，续跑也要指定同一份 `--decisions` 清单。封装模块更新后，首次运行 `preview` 或 `merge` 会重新封装对应的 M4B，仍然直接复制 AAC 包。
- **遇到 AAC 接缝报错、配置变化或尾端静音警示？** 参阅[接缝复核与验收说明](docs/verification.md)，其中列出复测步骤和通过条件。

## 开发与许可

命令入口保留在项目根目录。修改 [音频处理模块](audiobook_forge/) 时，在 [tests/](tests/) 中补充对应的回归测试。默认测试使用临时文件和合成波形，无需个人音源。

```sh
.venv/bin/python -m unittest discover -v
swiftc -typecheck verify_apple.swift
```

贡献代码前请阅读 [AGENTS.md](AGENTS.md)。报告和清单含本地路径及书籍信息。实验音频、本地工具和用 `--out` 自定义文件名的报告请保存在 `.work/` 或仓库外，分享问题时先脱敏。源码采用 [MIT 许可证](LICENSE)。
