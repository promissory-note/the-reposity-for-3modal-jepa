"""Half-open media windows and conservative boundaries for subtitles."""

from dataclasses import dataclass, replace

from .subtitle_parser import split_segment_at


class SlicingError(ValueError):
    pass


@dataclass(frozen=True)
class Window:
    context_start: float
    context_end: float
    future_start: float
    future_end: float

    def future_bins(self, count):
        if count <= 0:
            raise SlicingError("positive bin count required")
        dt = (self.future_end - self.future_start) / count
        return [
            (self.future_start + i * dt, self.future_start + (i + 1) * dt)
            for i in range(count)
        ]


def make_window(t):
    return Window(t - 4.0, t, t, t + 1.0)


def validate_window(window, media_duration):
    if (
        not 0
        <= window.context_start
        < window.context_end
        == window.future_start
        < window.future_end
        <= media_duration
    ):
        raise SlicingError("window outside media")


def sample_times(start, end, fps):
    if end <= start or fps <= 0:
        raise SlicingError("invalid sampling interval")
    return [start + i / fps for i in range(round((end - start) * fps))]


def check_temporal_leakage(window, context, future):
    for side, rows in (("context", context), ("future", future)):
        lo, hi = getattr(window, side + "_start"), getattr(window, side + "_end")
        if any(
            not lo <= s.start < s.end <= s.extra.get("original_stop", s.end) <= hi
            for s in rows
        ):
            raise SlicingError(f"crossing event in {side}")


def assign_text_to_windows(
    segments,
    window,
    context_text_type="speech_transcript",
    future_text_type="future_transcript",
):
    context, future, rejected = [], [], []
    for segment in segments:
        for part in split_segment_at(segment, window.context_end):
            if not part.validity_mask:
                rejected.append(part)
                continue
            if window.context_start <= part.start < part.end <= window.context_end:
                group, kind, cutoff = context, context_text_type, window.context_end
            elif window.future_start <= part.start < part.end <= window.future_end:
                group, kind, cutoff = future, future_text_type, window.future_end
            else:
                rejected.append(
                    replace(part, validity_mask=False, boundary_status="outside_window")
                )
                continue
            if part.extra.get("original_stop", part.end) > cutoff:
                rejected.append(
                    replace(
                        part, validity_mask=False, boundary_status="crosses_ambiguous"
                    )
                )
                continue
            group.append(replace(part, text_type=kind or part.text_type))
    return context, future, rejected
