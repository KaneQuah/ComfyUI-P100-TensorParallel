"""SaveVideoFrameThreads: ComfyUI's Save Video, ~1 s faster per 5 s clip on a many-core host.

Stock Save Video converts each float frame to uint8 inside its encode loop, and PyAV opens libx264 with slice
threads only.  The 121 frames of a 704x1280 clip come out of the VAE channel-planar, so each frame's conversion
and its wrap into an av.VideoFrame also copy strided memory, in the encoder's thread.  This node converts all
frames to packed uint8 at once (the same truncation as Save Video, so the encoder gets the same bytes) and opens
H.264 with frame threads, then runs Save Video's own code: 2.07 -> 0.98 s on 20 host threads, 45.75 vs 45.64 dB
PSNR against the source frames.  Other codecs, 10-bit output and non-tensor videos take Save Video's path as is."""
import contextlib

import torch
from comfy_api.latest._input_impl import video_types as _vt
from comfy_api.latest._util import VideoComponents
from comfy_extras.nodes_video import SaveVideo


@contextlib.contextmanager
def _frame_threads():
    orig = _vt.video_encoder_options

    def options(codec, crf, preset=None):
        o = orig(codec, crf, preset)
        if codec == _vt.VideoCodec.H264:
            o.setdefault("thread_type", "frame")   # an FFmpeg codec option, applied when the encoder opens
        return o
    _vt.video_encoder_options = options
    try:
        yield
    finally:
        _vt.video_encoder_options = orig


class _U8Frame:
    """A packed uint8 frame that passes through Save Video's per-frame `(f * 255).clamp(0, 255).byte().cpu()
    .numpy()` unchanged (it is already that result)."""
    __slots__ = ("a",)

    def __init__(self, a):
        self.a = a

    def __mul__(self, _):
        return self

    def clamp(self, *_):
        return self

    def byte(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _U8Frames:
    def __init__(self, u8):
        self.u8, self.shape = u8, u8.shape

    def __iter__(self):
        return (_U8Frame(f) for f in self.u8)

    def __len__(self):
        return self.shape[0]


def _packed_u8(video):
    """video with its frames converted once to packed uint8 (8-bit tensor videos), else None."""
    if not isinstance(video, _vt.VideoFromComponents) or video.get_bit_depth() >= 10:
        return None
    c = video.get_components()
    if not isinstance(c.images, torch.Tensor) or c.images.dim() != 4:
        return None
    u8 = (c.images * 255).clamp_(0, 255).to(torch.uint8).cpu().contiguous().numpy()
    return _vt.VideoFromComponents(VideoComponents(images=_U8Frames(u8), frame_rate=c.frame_rate, audio=c.audio,
                                                   metadata=c.metadata, alpha=c.alpha),
                                   bit_depth=video.get_bit_depth(), color_space=video.get_color_space())


class SaveVideoFrameThreads(SaveVideo):
    @classmethod
    def define_schema(cls):
        s = super().define_schema()
        s.node_id = "SaveVideoFrameThreads"
        s.display_name = "Save Video (frame threads)"
        s.search_aliases = ["export video fast"]
        s.essentials_category = None
        s.description = ("Save Video with the frames converted once and libx264 frame threads (H.264 ~2x faster "
                         "on many-core hosts, same frames in).")
        return s

    @classmethod
    def execute(cls, video, filename_prefix, format, codec=None):
        name = (format.get("codec") or codec or {}).get("codec") if isinstance(format, dict) else \
            (codec or {}).get("codec")
        fmt = format["format"] if isinstance(format, dict) else format
        fast = None if name == "av1" or fmt == "webm" else _packed_u8(video)
        if fast is None:
            return super().execute(video, filename_prefix, format, codec)
        with _frame_threads():
            out = super().execute(fast, filename_prefix, format, codec)
        out.args = (video,)    # downstream gets the input video, unchanged
        return out


NODE_CLASS_MAPPINGS = {"SaveVideoFrameThreads": SaveVideoFrameThreads}
NODE_DISPLAY_NAME_MAPPINGS = {"SaveVideoFrameThreads": "Save Video (frame threads)"}
