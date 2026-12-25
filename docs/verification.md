# 接缝复核与验收说明

常规处理按 [README](../README.md) 完成。以下命令沿用其中的 `PY`、`INPUT`、`OUTPUT`，在项目根目录执行。

## 单集能解码，合并时出现 AAC 错误

先检查出错集与前一集的交界。扫描会把相邻集的末尾和开头拼成临时短片，复测原始 AAC 包。

```sh
TRIM="$OUTPUT/manifests/trim-results.json"
SEAMS="$OUTPUT/manifests/seam-scan.json"
"$PY" scan_seams.py "$TRIM" --out "$SEAMS"
```

按 `summary` 决定下一步。

- `failures` 为 0 时，已测接缝通过。配置不兼容而跳过的接缝计入 `skipped`，核对分卷计划是否在这些位置分开。
- `failures` 大于 0 时，检查失败集号和 `adjustments`。只有在原切点前的已确认静段多保留完整 AAC 包，且复测成功，才会产生调整建议。没有建议的失败项需要单独检查音源和错误记录。
- 有可用建议时，下面的命令会重新核对文件哈希、重复区末点和静段，复现原错误并验证新切点。原检测清单保持不变。

```sh
DECISIONS="$OUTPUT/manifests/detect-results.seam-adjusted.json"
"$PY" adjust_seams.py --detect "$OUTPUT/manifests/detect-results.json" \
  --trim "$TRIM" --suggestions "$SEAMS" --out "$DECISIONS" &&
  "$PY" forge.py trim -i "$INPUT" -o "$OUTPUT" --decisions "$DECISIONS" &&
  "$PY" audit_trim.py "$TRIM" --out "$OUTPUT/manifests/trim-audit.json" &&
  "$PY" scan_seams.py "$TRIM" --out "$OUTPUT/manifests/seam-retest.json"
```

确认复测的 `failures` 为 0、裁后质检的 `flagged` 为空，并试听调整过的接缝。后续裁切和分卷始终使用同一份调整清单。

```sh
"$PY" forge.py merge -i "$INPUT" -o "$OUTPUT" --decisions "$DECISIONS" --confirmed &&
  swift verify_apple.swift --full "$OUTPUT/manifests/chapter-mapping.json"
```

## 如何判断音质和时长是否变化

**AAC 数据。** 裁切会核对解码配置、包时戳和保留区间内每个包的内容。整集保留时还要核对整个文件的 SHA-256。合并后再次逐包比较 M4B 与裁后的各集，并完整解码物理音轨。封装后 `ffprobe` 的 profile 名称偶尔会变化，可在报告中核实 AudioSpecificConfig 和包内容的校验结果。

**章节时长。** MP4 编辑列表描述实际播放区间。少量源文件的标称时长因容器时钟取整而超出音轨末点。程序只在原编辑列表和末包能证明误差来自取整时，采用实际可播放样本数。`timeline_adjustments` 记录差值。

**配置切换。** 不同配置通常分卷。仅已验证的一组 44.1 kHz 双声道 AAC 配置可在卷内切换。若切换后的原样集带编码填充，程序会先播放源首包中已验证为双声道静音的一个采样，让 Apple 初始化新配置。`apple_preroll` 记录这一采样，章表计入其时长。

## 如何解读 Apple 验收

FFmpeg 按编辑列表读取时可能在切换点重复读取预滚包。报告会区分物理包数和默认读法的包数。Apple 验收另用 AVFoundation 核对实际播放时间轴。

- 普通模式核对卷时长、章节标题与起止时间、封面和音轨连续性，在每个章首及配置切换处读取 PCM。跨卷的配置变化计入下一卷的切换次数。
- `--full` 还要逐卷解码，核对连续时间戳和每声道样本总数，允许一个采样的取整误差。
- 仅当超出的样本都位于播放末端之外的最后一个缓冲区、少于一个 AAC 包、双声道均为数字静音，且独立重读末段样本数精确吻合时，才会带警示通过。其他校验失败会返回非零状态。按失败卷号复核，全部通过后再导入。
