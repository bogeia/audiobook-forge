"""Find corroborated, quiet cuts at the two ends of an audiobook episode."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import subprocess

import numpy as np
from scipy.signal import butter, correlate, sosfiltfilt


_PCM_RATE = 8000
_RATE = 4000
_HOP = _RATE // 100
_FRAME = 5 * _HOP
_ANCHOR = 2 * _RATE
_MIN_REPEAT = 3 * _RATE
# The low band stays consistent across the sample encodings and volume changes.
_LOWPASS = butter(6, 850, fs=_PCM_RATE, output="sos")
_FRAME_NCC = 0.72
_ANCHOR_NCC = 0.86
_QUIET_RMS = 0.0005
_QUIET_PEAK = 0.0025


@dataclass(frozen=True)
class _Edge:
    wave: np.ndarray
    rms: np.ndarray
    peak: np.ndarray
    end_offset: float


@dataclass(frozen=True)
class _Template:
    number: int
    path: str
    edge: _Edge
    begin: int
    end: int
    anchors: tuple


@dataclass(frozen=True)
class _Model:
    head: float
    tail: float
    head_templates: tuple
    tail_templates: tuple
    head_threshold: float
    tail_threshold: float


def _read_edge(row, window, tail):
    duration = float(row["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("音频时长无效")
    length = min(duration, window)
    start = duration - length if tail else 0.0
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-ss", f"{start:.6f}",
        "-i", row["path"], "-map", "0:a:0", "-t", f"{length:.6f}",
        "-ac", "2", "-ar", str(_PCM_RATE), "-f", "f32le", "pipe:1",
    ]
    process = subprocess.run(command, capture_output=True, check=True, timeout=60)
    pcm = np.frombuffer(process.stdout, dtype="<f4").reshape(-1, 2)
    end_offset = length - len(pcm) / _PCM_RATE if tail else 0.0
    hop = 2 * _HOP
    if len(pcm) < 2 * _MIN_REPEAT or abs(end_offset) > 0.06 or not np.isfinite(pcm).all():
        raise ValueError("音频解码窗口的时长或样本无效")
    if tail:
        pcm = pcm[::-1]
    wave = sosfiltfilt(_LOWPASS, pcm.mean(axis=1))[::2].astype(np.float32)
    frames = pcm[:len(pcm) // hop * hop].reshape(-1, hop, 2)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak = np.max(np.abs(frames), axis=1)
    return _Edge(wave, rms, peak, end_offset)


def _quiet(edge):
    return ((edge.rms <= _QUIET_RMS) & (edge.peak <= _QUIET_PEAK)).all(axis=1)


def _aligned(wave, shift, size):
    aligned = np.zeros(size, dtype=np.float32)
    start = max(0, shift)
    stop = min(size, len(wave) + shift)
    if start < stop:
        aligned[start:stop] = wave[start - shift:stop - shift]
    return aligned


def _compare(target, reference, shift):
    size = min(len(target.wave) // _FRAME, len(target.rms) // 5) * _FRAME
    x = target.wave[:size].reshape(-1, _FRAME)
    centered_x = x - x.mean(axis=1, keepdims=True)
    x_power = np.mean(centered_x**2, axis=1)
    scores = []
    ref_powers = []
    for delta in (-1, 0, 1):
        y = _aligned(reference.wave, shift + delta, size).reshape(-1, _FRAME)
        y -= y.mean(axis=1, keepdims=True)
        y_power = np.mean(y**2, axis=1)
        ncc = np.mean(centered_x * y, axis=1) / np.sqrt(np.maximum(x_power * y_power, 1e-24))
        scores.append(ncc)
        ref_powers.append(y_power)

    best = np.argmax(scores, axis=0)
    frames = np.arange(len(x_power))
    score = np.array(scores)[best, frames]
    y_power = np.array(ref_powers)[best, frames]
    gain = np.sqrt(x_power / np.maximum(y_power, 1e-12))
    energetic = (x_power > 1e-10) & (y_power > 1e-10)
    gain_samples = gain[energetic & (score >= 0.92) & (x_power > 1e-6)]
    level = float(np.median(gain_samples)) if gain_samples.size else 1.0
    rms = target.rms[:len(frames) * 5].reshape(-1, 5, 2).max(axis=(1, 2))
    offsets = (frames * 5 - round(shift / _HOP))[:, None] + np.arange(-1, 6)
    padded_rms = np.pad(reference.rms.max(axis=1), (1, 1))
    reference_rms = padded_rms[np.clip(offsets + 1, 0, len(reference.rms) + 1)].max(axis=1)
    match = (
        energetic & (score >= _FRAME_NCC)
        & (gain >= 0.45 * level) & (gain <= 2.2 * level)
        & (rms <= 2.2 * reference_rms * level + _QUIET_RMS)
    )
    active = ~_quiet(target)[:len(frames) * 5].reshape(-1, 5).all(axis=1)
    return match, active, score


def _observe(target, reference, shift):
    matched, active, scores = _compare(target, reference, shift)
    unexplained = np.flatnonzero(active & ~matched)
    stop = int(unexplained[0]) if unexplained.size else len(matched)
    supported = np.flatnonzero(matched[:stop] & active[:stop])
    if len(supported) * _FRAME < _MIN_REPEAT:
        return None, "重复区外有未匹配的声音" if unexplained.size else "连续重复证据不足"
    if not unexplained.size:
        return None, "搜索窗口未覆盖重复区与正文的交界"
    if np.count_nonzero(matched[stop:] & active[stop:]) * _FRAME >= _RATE // 2:
        return None, "重复区内夹有未匹配的声音"
    begin = int(supported[0]) * _FRAME
    end = (int(supported[-1]) + 1) * _FRAME
    return (begin, end, float(np.median(scores[supported]))), ""


def _find_pause(edge, end):
    quiet = _quiet(edge)
    first = max(0, end // _HOP - 5)
    last = min(len(quiet), end // _HOP + 70)
    transitions = np.flatnonzero(np.diff(np.r_[False, quiet[first:last], False])) + first
    for start, stop in transitions.reshape(-1, 2):
        if start <= end // _HOP + 2 and stop >= end // _HOP and stop - start >= 14:
            # Leave part of the measured pause on the content side of the cut.
            cut = min(start + 20, (start + stop) // 2)
            if cut >= end // _HOP:
                return int(cut), int(start), int(stop)
    return None


def _anchors(edge, begin, end):
    wave = edge.wave
    anchor_size = min(_ANCHOR, (end - begin) // 2)
    middle = (begin + end) // 2
    starts = []
    for left, right in ((begin, middle), (middle, end)):
        options = range(left, right - anchor_size + 1, 10 * _HOP)
        start = max(options, key=lambda index: np.std(wave[index:index + anchor_size]))
        starts.append(start)
    return tuple((start, start + anchor_size) for start in starts)


def _ncc(target, query):
    size = len(query)
    query = query - query.mean()
    norm = float(np.linalg.norm(query))
    if norm < 1e-5 or len(target) < size:
        return np.empty(0)
    sums = np.r_[0.0, np.cumsum(target, dtype=np.float64)]
    powers = np.r_[0.0, np.cumsum(target**2, dtype=np.float64)]
    variance = powers[size:] - powers[:-size] - (sums[size:] - sums[:-size])**2 / size
    dot = correlate(target, query, mode="valid", method="fft")
    return np.clip(dot / (norm * np.sqrt(np.maximum(variance, size * 1e-10))), -1, 1)


def _locate(target, template):
    peaks = []
    alignments = []
    for start, end in template.anchors:
        scores = _ncc(target.wave, template.edge.wave[start:end])
        if not scores.size:
            return 0.0, None
        strongest = int(np.argmax(scores))
        peaks.append(float(scores[strongest]))
        alignments.append(strongest - start)
    score = max(0.0, min(peaks))
    if abs(alignments[0] - alignments[1]) > 3:
        return score, None
    return score, alignments[int(np.argmax(peaks))]


def _pair(target, reference):
    # The coarse lag only proposes an alignment. Local NCC must support the repeated range.
    seed = reference.wave[:len(reference.wave) // 2]
    shift = int(np.argmax(correlate(target.wave, seed, method="fft"))) - len(seed) + 1
    left, _ = _observe(target, reference, shift)
    if left is None or _find_pause(target, left[1]) is None:
        return None
    right, _ = _observe(reference, target, -shift)
    if right is None or _find_pause(reference, right[1]) is None:
        return None
    if abs(left[1] - right[1] - shift) > 4 * _FRAME:
        return None
    return left, right


def _train_side(rows, edges, requested_threshold):
    peers = {index: {} for index, edge in enumerate(edges) if edge is not None}
    for index in peers:
        for other in peers:
            if other <= index or any(rows[index][key] == rows[other][key] for key in ("number", "path")):
                continue
            pair = _pair(edges[index], edges[other])
            if pair is not None:
                peers[index][other], peers[other][index] = pair

    templates = []
    groups = []
    scores = []
    remaining = set(peers)
    while remaining:
        center = max(remaining, key=lambda index: (len(peers[index].keys() & remaining), -index))
        members = sorted(peers[center].keys() & remaining)
        if not members:
            break
        members = [center, *members]
        remaining.difference_update(members)
        selected = sorted(members, key=lambda index: (-len(peers[index].keys() & set(members)), index))[:3]
        groups.append({"members": [rows[index]["number"] for index in members],
                       "templates": [rows[index]["number"] for index in selected]})
        for index in selected:
            observations = [obs for other, obs in peers[index].items() if other in members]
            begin = int(np.median([obs[0] for obs in observations]))
            end = int(np.median([obs[1] for obs in observations]))
            row = rows[index]
            edge = edges[index]
            template = _Template(row["number"], row["path"], edge, begin, end, _anchors(edge, begin, end))
            templates.append(template)
            for other in peers[index].keys() & set(members):
                score, shift = _locate(edges[other], template)
                if shift is not None:
                    scores.append(score)

    learned = max(_ANCHOR_NCC, min(0.95, float(np.quantile(scores, 0.05)) - 0.035)) if scores else _ANCHOR_NCC
    threshold = learned if requested_threshold is None else float(requested_threshold)
    summary = {
        "threshold": round(threshold, 5),
        "frame_threshold": _FRAME_NCC,
        "cross_sample_pair_count": sum(len(items) for items in peers.values()) // 2,
        "anchor_calibration_count": len(scores),
        "min_positive_anchor_ncc": round(min(scores), 5) if scores else None,
        "groups": groups,
        "unclassified": sorted(rows[index]["number"] for index in remaining),
    }
    return tuple(templates), threshold, summary


def train(samples, head=45.0, tail=25.0, threshold=None):
    """Learn independent templates from sample rows and report the calibration."""
    if not all(math.isfinite(window) and window >= 4 for window in (head, tail)):
        raise ValueError("检测窗口须至少为 4 秒")
    if threshold is not None and not 0 < threshold <= 1:
        raise ValueError("相关性阈值须大于 0 且不超过 1")
    rows = sorted(samples, key=lambda row: row["number"])

    def decode(row):
        edges = []
        errors = {}
        for side, window in (("head", head), ("tail", tail)):
            try:
                edges.append(_read_edge(row, window, side == "tail"))
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                edges.append(None)
                errors[side] = _decode_error(error)
        return *edges, errors

    with ThreadPoolExecutor(max_workers=6) as pool:
        decoded = list(pool.map(decode, rows))
    heads, head_threshold, head_summary = _train_side(rows, [item[0] for item in decoded], threshold)
    tails, tail_threshold, tail_summary = _train_side(rows, [item[1] for item in decoded], threshold)
    return _Model(head, tail, heads, tails, head_threshold, tail_threshold), {
        "sample_numbers": [row["number"] for row in rows],
        "decode_errors": {str(row["number"]): item[2] for row, item in zip(rows, decoded) if item[2]},
        "head": head_summary,
        "tail": tail_summary,
    }


def _decode_error(error):
    if isinstance(error, subprocess.CalledProcessError):
        return "解码失败，ffmpeg 退出状态 " + str(error.returncode)
    return str(error)


def _decide(row, target, templates, threshold):
    proposals = []
    best = None
    for template in templates:
        if template.number == row["number"] or template.path == row["path"]:
            continue
        score, shift = _locate(target, template)
        result = {"seconds": 0.0, "score": round(score, 5), "template": template.number}
        if score < threshold:
            result["reason"] = "锚点波形相关性低于阈值"
        elif shift is None:
            result["reason"] = "两个锚点的移位不一致"
        else:
            # Do not use any of the template episode's unverified interior as a reference.
            reference = _Edge(template.edge.wave[:template.end], template.edge.rms[:template.end // _HOP],
                              template.edge.peak[:template.end // _HOP], template.edge.end_offset)
            evidence, reason = _observe(target, reference, shift)
            result["reason"] = reason
            if evidence is not None:
                begin, end, frame_score = evidence
                if abs(end - template.end - shift) > 4 * _FRAME:
                    result["reason"] = "重复证据未到达模板边界"
                else:
                    pause = _find_pause(target, end)
                    if pause is None:
                        result["reason"] = "重复区和正文之间没有可确认的安静切点"
                    else:
                        cut, start, stop = pause
                        result.update(seconds=round(cut / 100 + target.end_offset, 5),
                                      matched_start=round(begin / _RATE, 5),
                                      matched_end=round(end / _RATE, 5),
                                      frame_ncc=round(frame_score, 5),
                                      shift=round(shift / _RATE, 5),
                                      pause_frames=stop - start,
                                      pause_rms_by_channel=target.rms[start:stop].max(axis=0).tolist(),
                                      pause_peak_by_channel=target.peak[start:stop].max(axis=0).tolist())
                        proposals.append(result)
        if best is None or result["score"] > best["score"]:
            best = result

    if proposals:
        best = max(proposals, key=lambda item: item["score"])
        if max(item["seconds"] for item in proposals) - min(item["seconds"] for item in proposals) > 0.12:
            return {**best, "seconds": 0.0, "reason": "多个模板给出的切点不一致"}
        return best
    return best or {"seconds": 0.0, "score": 0.0, "reason": "缺少来自其他集的重复模板"}


def analyze(row, model):
    """Suggest removal durations independently for both edges without writing audio."""
    result = {}
    for side in ("head", "tail"):
        try:
            edge = _read_edge(row, getattr(model, side), side == "tail")
            decision = _decide(row, edge, getattr(model, f"{side}_templates"), getattr(model, f"{side}_threshold"))
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            decision = {"seconds": 0.0, "score": 0.0, "reason": _decode_error(error)}
        result[side] = decision.pop("seconds")
        result.update({f"{side}_{key}": value for key, value in decision.items()})
    if result["head"] and result["tail"] and result["head"] + result["tail"] >= float(row["duration"]):
        for side in ("head", "tail"):
            result[side] = 0.0
            result[f"{side}_reason"] = "两侧切点会移除整集"
    return result
