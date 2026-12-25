import AudioToolbox
import AVFoundation
import CoreMedia
import Foundation
import ImageIO

struct Manifest: Decodable {
    let volumes: [Volume]
    let episodes: [Episode]?
}

struct Volume: Decodable {
    let path: String
    let duration: Double
    let chapters: [Chapter]
}

struct Chapter: Decodable {
    let number: Int
    let title: String
    let start: Double
    let end: Double
}

struct Episode: Decodable {
    let number: Int
    let sourceExtradataHash: String?
    let extradataHash: String?

    enum CodingKeys: String, CodingKey {
        case number
        case sourceExtradataHash = "source_extradata_hash"
        case extradataHash = "extradata_hash"
    }
}

struct VerificationError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

func require(_ condition: @autoclosure () -> Bool, _ message: @autoclosure () -> String) throws {
    if !condition() { throw VerificationError(message: message()) }
}

func verifyTimeline(_ actual: Double, _ expected: Double, _ field: String) throws {
    try require(actual.isFinite && expected.isFinite && abs(actual - expected) <= 0.002,
                "\(field)不一致（Apple \(actual) 秒，清单 \(expected) 秒）")
}

func aacPacketDuration(_ track: AVAssetTrack) async throws -> CMTime? {
    let formats = try await track.load(.formatDescriptions)
    let aac: Set<AudioFormatID> = [kAudioFormatMPEG4AAC, kAudioFormatMPEG4AAC_HE, kAudioFormatMPEG4AAC_HE_V2]
    let durations = formats.compactMap { format -> CMTime? in
        guard let audio = CMAudioFormatDescriptionGetStreamBasicDescription(format)?.pointee,
              aac.contains(audio.mFormatID), audio.mFramesPerPacket > 0,
              let rate = CMTimeScale(exactly: audio.mSampleRate), rate > 0 else { return nil }
        return CMTime(value: Int64(audio.mFramesPerPacket), timescale: rate)
    }
    guard durations.count == formats.count else { return nil }
    return durations.min { CMTimeCompare($0, $1) < 0 }
}

func isSilentPCMSuffix(_ bytes: CMBlockBuffer, stream: AudioStreamBasicDescription,
                       frames: Int, excess: Int) -> Bool {
    guard excess > 0, excess <= frames, stream.mChannelsPerFrame == 2, stream.mBitsPerChannel == 16,
          stream.mFormatFlags & kAudioFormatFlagIsSignedInteger != 0,
          stream.mFormatFlags & kAudioFormatFlagIsNonInterleaved == 0,
          stream.mBytesPerFrame == 4,
          CMBlockBufferGetDataLength(bytes) == frames * 4 else { return false }
    var tail = [UInt8](repeating: 0, count: excess * 4)
    let status = tail.withUnsafeMutableBytes { data in
        CMBlockBufferCopyDataBytes(bytes, atOffset: (frames - excess) * 4,
                                   dataLength: data.count, destination: data.baseAddress!)
    }
    return status == noErr && tail.allSatisfy { $0 == 0 }
}

func readPCM(asset: AVURLAsset, track: AVAssetTrack, range: CMTimeRange, full: Bool = false,
             aacFrame: CMTime? = nil) throws -> (samples: Int64, rate: CMTimeScale, silentPastEnd: Int64) {
    let reader = try AVAssetReader(asset: asset)
    reader.timeRange = range
    let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
        AVFormatIDKey: kAudioFormatLinearPCM,
        AVLinearPCMBitDepthKey: 16,
        AVLinearPCMIsFloatKey: false,
        AVLinearPCMIsBigEndianKey: false,
        AVLinearPCMIsNonInterleaved: false,
    ])
    output.alwaysCopiesSampleData = false
    try require(reader.canAdd(output), "Apple 无法建立线性 PCM 输出")
    reader.add(output)
    guard reader.startReading() else {
        throw reader.error ?? VerificationError(message: "Apple 无法从 \(range.start.seconds) 秒开始读取")
    }
    defer { if reader.status == .reading { reader.cancelReading() } }

    var coverage = range.start.seconds
    var samples: Int64 = 0
    var rate: CMTimeScale?
    var firstSample: Int64 = 0
    var endSample: Int64 = 0
    var silentPastEnd: Int64 = 0
    while let buffer = output.copyNextSampleBuffer() {
        guard let format = CMSampleBufferGetFormatDescription(buffer),
              let stream = CMAudioFormatDescriptionGetStreamBasicDescription(format)?.pointee,
              stream.mFormatID == kAudioFormatLinearPCM, stream.mSampleRate > 0,
              let currentRate = CMTimeScale(exactly: stream.mSampleRate),
              let bytes = CMSampleBufferGetDataBuffer(buffer), CMBlockBufferGetDataLength(bytes) > 0 else {
            throw VerificationError(message: "Apple 未返回有效 PCM 样本")
        }
        let pts = CMSampleBufferGetPresentationTimeStamp(buffer)
        let count = CMSampleBufferGetNumSamples(buffer)
        try require(pts.isNumeric && count > 0, "Apple PCM 样本的时间或数量无效")
        if rate == nil {
            rate = currentRate
            firstSample = CMTimeConvertScale(range.start, timescale: currentRate, method: .roundHalfAwayFromZero).value
            endSample = CMTimeConvertScale(range.end, timescale: currentRate, method: .roundHalfAwayFromZero).value
        }
        if full {
            try require(rate == currentRate, "Apple 全卷 PCM 的采样率发生变化")
            let position = CMTimeConvertScale(pts, timescale: currentRate, method: .roundHalfAwayFromZero).value
            let expected = firstSample + samples
            try require(position == expected,
                        "Apple 全卷 PCM 的 PTS 在 \(Double(expected) / Double(currentRate)) 秒不连续"
                        + "（实际样本 \(position)，预期 \(expected)，差 \(position - expected)）")
            let pastEnd = position + Int64(count) - endSample
            if pastEnd > 1, let aacFrame {
                let extraDuration = CMTime(value: pastEnd, timescale: currentRate)
                let rawDuration = CMTime(value: Int64(count), timescale: currentRate)
                try require(silentPastEnd == 0 && position <= endSample && CMTimeCompare(extraDuration, aacFrame) < 0
                            && CMTimeCompare(pts, CMSampleBufferGetOutputPresentationTimeStamp(buffer)) == 0
                            && CMTimeCompare(rawDuration, CMSampleBufferGetOutputDuration(buffer)) == 0
                            && isSilentPCMSuffix(bytes, stream: stream, frames: count, excess: Int(pastEnd)),
                            "Apple PCM 超出播放末端 \(pastEnd) 个样本，末缓冲静音证据不完整")
                silentPastEnd = pastEnd
            }
        } else {
            let time = pts.seconds
            try require(time <= coverage + 0.002,
                        "Apple PCM 时间轴在 \(coverage) 秒后有间断（下一段 \(time) 秒）")
            coverage = max(coverage, time + Double(count) / stream.mSampleRate)
        }
        samples += Int64(count)
    }
    if let error = reader.error { throw error }
    guard reader.status == .completed, let rate, samples > 0 else {
        throw VerificationError(message: "Apple PCM 读取未完成或没有样本")
    }
    if full {
        let expected = endSample - firstSample
        try require(abs(samples - silentPastEnd - expected) <= 1,
                    "Apple 全卷 PCM 样本数为 \(samples)，预期 \(expected)")
    } else {
        try require(coverage >= range.end.seconds - 0.002,
                    "Apple PCM 只读到 \(coverage) 秒，预期覆盖到 \(range.end.seconds) 秒")
    }
    return (samples, rate, silentPastEnd)
}

func seekPCM(asset: AVURLAsset, track: AVAssetTrack, from start: Double, through stop: Double) throws {
    let timescale: CMTimeScale = 1_000_000
    let range = CMTimeRange(start: CMTime(seconds: start, preferredTimescale: timescale),
                            end: CMTime(seconds: stop, preferredTimescale: timescale))
    _ = try readPCM(asset: asset, track: track, range: range)
}

func verifyArtwork(_ asset: AVURLAsset, expected: Data?) async throws -> Bool {
    let metadata = try await asset.loadMetadata(for: .iTunesMetadata)
    let artwork = metadata.first { $0.identifier == .iTunesMetadataCoverArt }
    guard let artwork else {
        try require(expected == nil, "Apple 读不到应有的内嵌封面")
        return false
    }
    guard let data = try await artwork.load(.dataValue),
          let image = CGImageSourceCreateWithData(data as CFData, nil),
          CGImageSourceCreateImageAtIndex(image, 0, nil) != nil else {
        throw VerificationError(message: "Apple 无法解码内嵌封面")
    }
    if let expected { try require(data == expected, "Apple 读到的内嵌封面与源封面不同") }
    return true
}

func verify(_ volume: Volume, relativeTo folder: URL, artwork: Data?,
            configurationChanges: Set<Int>, changesAfter: Set<Int>, full: Bool) async throws -> String {
    let path = URL(fileURLWithPath: (volume.path as NSString).expandingTildeInPath,
                   relativeTo: folder).standardizedFileURL
    let asset = AVURLAsset(url: path, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
    let (duration, playable) = try await asset.load(.duration, .isPlayable)
    try require(playable, "AVURLAsset 返回 isPlayable=false")
    try verifyTimeline(duration.seconds, volume.duration, "卷时长")
    try require(!volume.chapters.isEmpty, "清单没有章节")

    let locales = try await asset.load(.availableChapterLocales)
    guard let locale = locales.first else { throw VerificationError(message: "Apple 读不到章节") }
    let chapters = try await asset.loadChapterMetadataGroups(withTitleLocale: locale, containingItemsWithCommonKeys: [])
    try require(chapters.count == volume.chapters.count, "Apple 的章节数量与清单不一致")
    var chapterEnd = 0.0
    for (chapter, expected) in zip(chapters, volume.chapters) {
        let item = chapter.items.first(where: { $0.commonKey == .commonKeyTitle }) ?? chapter.items.first
        let title = try await item?.load(.stringValue)
        try require(title == expected.title, "第 \(expected.number) 集的 Apple 章节标题不一致")
        try require(expected.end > expected.start, "第 \(expected.number) 集的清单时长无效")
        try verifyTimeline(expected.start, chapterEnd, "第 \(expected.number) 集清单起点")
        try verifyTimeline(chapter.timeRange.start.seconds, expected.start, "第 \(expected.number) 集章首")
        try verifyTimeline(chapter.timeRange.end.seconds, expected.end, "第 \(expected.number) 集章尾")
        chapterEnd = expected.end
    }
    try verifyTimeline(chapterEnd, volume.duration, "末章结束时间")

    let hasCover = try await verifyArtwork(asset, expected: artwork)
    let tracks = try await asset.loadTracks(withMediaType: .audio)
    try require(tracks.count == 1, "Apple 未读到唯一音轨")
    let track = tracks[0]
    let segments = try await track.load(.segments)
    try require(!segments.isEmpty, "Apple 音轨没有时间片段")
    var segmentEnd = 0.0
    var segmentDuration = 0.0
    for (index, segment) in segments.enumerated() {
        let target = segment.timeMapping.target
        let length = target.duration.seconds
        try require(length.isFinite && length >= 0, "Apple 音轨片段 \(index + 1) 的时长无效")
        if length == 0 { continue }
        try require(!segment.isEmpty, "Apple 音轨片段 \(index + 1) 为 \(length) 秒空段")
        try verifyTimeline(target.start.seconds, segmentEnd, "音轨片段 \(index + 1) 起点")
        segmentEnd = target.end.seconds
        segmentDuration += length
    }
    try verifyTimeline(segmentDuration, volume.duration, "Apple 音轨片段总时长")
    try verifyTimeline(segmentEnd, volume.duration, "Apple 最末音轨片段结束时间")

    var fullStatus = ""
    if full {
        let range = CMTimeRange(start: .zero, end: duration)
        let frame = try await aacPacketDuration(track)
        let pcm = try readPCM(asset: asset, track: track, range: range, full: true, aacFrame: frame)
        let expected = Int64((volume.duration * Double(pcm.rate)).rounded())
        let presented = pcm.samples - pcm.silentPastEnd
        try require(abs(presented - expected) <= 1,
                    "Apple 全卷 PCM 样本数为 \(pcm.samples)，清单时长对应 \(expected)")
        fullStatus = "｜全卷 PCM \(pcm.samples) 样本/声道通过"
        if pcm.silentPastEnd > 0 {
            let tailFrames = min(Int64(pcm.rate) * 2, expected)
            try require(presented == expected && tailFrames > 0, "Apple 播放末端与清单样本位置不一致")
            let tailDuration = CMTime(value: tailFrames, timescale: pcm.rate)
            let tail = try readPCM(asset: asset, track: track,
                                   range: CMTimeRange(start: CMTimeSubtract(duration, tailDuration), end: duration),
                                   full: true)
            try require(tail.rate == pcm.rate && tail.samples == tailFrames,
                        "Apple 独立末段读取返回 \(tail.samples) 个样本，预期 \(tailFrames)")
            fullStatus += "｜警示：播放器时钟外的末缓冲含 \(pcm.silentPastEnd) 个双声道数字静音样本/声道"
                + "，播放区间 \(presented) 个，独立末段精确 \(tail.samples) 个"
        }
    }

    var transitions = 0
    for (index, chapter) in volume.chapters.enumerated() {
        do {
            try seekPCM(asset: asset, track: track, from: chapter.start, through: min(chapter.start + 0.2, chapter.end))
            if configurationChanges.contains(chapter.number) {
                transitions += 1
                if index > 0 {
                    let previous = volume.chapters[index - 1]
                    try seekPCM(asset: asset, track: track,
                                from: max(previous.start, chapter.start - 0.12),
                                through: min(chapter.end, chapter.start + 0.12))
                }
            }
            if index == volume.chapters.count - 1 && changesAfter.contains(chapter.number) {
                try seekPCM(asset: asset, track: track, from: max(chapter.start, chapter.end - 0.2), through: chapter.end)
            }
        } catch {
            throw VerificationError(message: "第 \(chapter.number) 集 PCM 跳转失败：\(error.localizedDescription)")
        }
    }
    return "\(path.lastPathComponent)｜\(chapters.count) 章｜\(String(format: "%.3f", duration.seconds)) 秒｜"
        + "\(segments.count) 个音轨片段｜\(transitions) 处配置切换｜封面\(hasCover ? "通过" : "无")｜PCM 跳转通过"
        + fullStatus
}

let flags = CommandLine.arguments.dropFirst()
let full = flags.contains("--full")
let files = flags.filter { $0 != "--full" }
guard files.count == 1, flags.count == (full ? 2 : 1), let manifestPath = files.first else {
    FileHandle.standardError.write(Data("用法：swift verify_apple.swift [--full] <chapter-mapping.json>\n".utf8))
    exit(2)
}

do {
    let mapping = URL(fileURLWithPath: (manifestPath as NSString).expandingTildeInPath)
        .standardizedFileURL
    let folder = mapping.deletingLastPathComponent()
    let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: mapping))
    try require(!manifest.volumes.isEmpty, "清单没有 M4B 卷")
    let coverPaths = [folder.appendingPathComponent("cover.jpg"),
                      folder.deletingLastPathComponent().appendingPathComponent("manifests/cover.jpg")]
    let expectedCover = try coverPaths.first(where: { FileManager.default.fileExists(atPath: $0.path) })
        .map { try Data(contentsOf: $0) }
    var configs: [Int: String] = [:]
    for episode in manifest.episodes ?? [] {
        configs[episode.number] = episode.sourceExtradataHash ?? episode.extradataHash
    }
    let chapterNumbers = manifest.volumes.flatMap { $0.chapters.map(\.number) }
    var configurationChanges: Set<Int> = []
    var changesAfter: Set<Int> = []
    for (left, right) in zip(chapterNumbers, chapterNumbers.dropFirst()) {
        if let previous = configs[left], let next = configs[right], previous != next {
            changesAfter.insert(left)
            configurationChanges.insert(right)
        }
    }
    var failures = 0
    for volume in manifest.volumes {
        do {
            print(try await verify(volume, relativeTo: folder, artwork: expectedCover,
                                   configurationChanges: configurationChanges, changesAfter: changesAfter, full: full))
        } catch {
            FileHandle.standardError.write(Data("\(volume.path) 验收失败：\(error.localizedDescription)\n".utf8))
            failures += 1
        }
    }
    print("Apple 验收通过 \(manifest.volumes.count - failures)/\(manifest.volumes.count) 卷")
    if failures > 0 { exit(1) }
} catch {
    FileHandle.standardError.write(Data("Apple 验收失败：\(error.localizedDescription)\n".utf8))
    exit(1)
}
