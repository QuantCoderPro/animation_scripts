"""
Hypnotic Mandelbrot deep-zoom -> vertical Facebook video (1080x1350, ~20 s).

- GPU compute: one @cuda.jit thread per pixel, float64 (needed for the deep zoom).
- Smooth (fractional) iteration coloring.
- Cyclic "electric" palette: navy -> blue -> cyan -> white -> gold -> red -> navy.
- Slowly rotating phase for shimmer.
- Exponential zoom with smoothstep easing.
- Only on-screen text: a subtle "QuantCoder" watermark (bottom corner).

Render target: RTX 4060. ~0.1 s/frame compute; a few minutes total.
"""

import math
import numpy as np
from numba import cuda
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
WIDTH, HEIGHT = 1080, 1350          # vertical 4:5
FPS = 24
N_FRAMES = 430                       # ~17.9 s of zoom
HOLD_SECONDS = 2.5                   # freeze on the final frame
OUT_PATH = "mandelbrot_zoom.mp4"

# Target: seahorse valley (spirals, ending on a mini-Mandelbrot)
CX = -0.74364388703715
CY = 0.13182590420533

H0 = 1.20                            # start half-height (whole set visible)
H1 = 2.6e-6                          # end half-height (~ x460,000)

LOG10_H0 = math.log10(H0)

# ----------------------------------------------------------------------------
# Cyclic "electric" palette (7 stops, last == first for a seamless loop)
# ----------------------------------------------------------------------------
PALETTE = np.array([
    [0.05, 0.05, 0.20],   # navy
    [0.00, 0.30, 0.80],   # blue
    [0.00, 0.80, 1.00],   # cyan
    [1.00, 1.00, 1.00],   # white
    [1.00, 0.80, 0.10],   # gold
    [0.90, 0.10, 0.10],   # red
    [0.05, 0.05, 0.20],   # navy (wrap)
], dtype=np.float64)
N_SEG = PALETTE.shape[0] - 1          # 6 segments


# ----------------------------------------------------------------------------
# CUDA kernel: one thread per pixel
# ----------------------------------------------------------------------------
@cuda.jit(fastmath=False)
def mandelbrot_kernel(out, width, height, cx, cy, half_h, max_iter, phase, pal):
    x, y = cuda.grid(2)
    if x >= width or y >= height:
        return

    # Pixel -> complex plane (square pixels: scale x by aspect ratio)
    half_w = half_h * (width / height)
    cr = cx + (x - width * 0.5) / (width * 0.5) * half_w
    ci = cy + (y - height * 0.5) / (height * 0.5) * half_h

    zr = 0.0
    zi = 0.0
    zr2 = 0.0
    zi2 = 0.0
    k = 0
    # escape radius 4  ->  |z|^2 > 16
    while (zr2 + zi2) <= 16.0 and k < max_iter:
        zi = 2.0 * zr * zi + ci
        zr = zr2 - zi2 + cr
        zr2 = zr * zr
        zi2 = zi * zi
        k += 1

    if k >= max_iter:
        # Interior: never escapes -> near-black
        out[y, x, 0] = 4
        out[y, x, 1] = 4
        out[y, x, 2] = 8
        return

    # Smooth iteration count:  nu = k + 1 - log(0.5*log|z|^2)/log2
    log_zn = math.log(zr2 + zi2)                  # = log|z|^2
    nu = k + 1.0 - math.log(0.5 * log_zn) / math.log(2.0)
    if nu < 0.0:
        nu = 0.0

    # Cyclic index
    t = (math.sqrt(nu) * 0.075 + phase) % 1.0
    if t < 0.0:
        t += 1.0

    seg_f = t * N_SEG
    seg = int(seg_f)
    if seg >= N_SEG:
        seg = N_SEG - 1
    frac = seg_f - seg
    omf = 1.0 - frac

    r = pal[seg, 0] * omf + pal[seg + 1, 0] * frac
    g = pal[seg, 1] * omf + pal[seg + 1, 1] * frac
    b = pal[seg, 2] * omf + pal[seg + 1, 2] * frac

    out[y, x, 0] = min(255, max(0, int(r * 255.0 + 0.5)))
    out[y, x, 1] = min(255, max(0, int(g * 255.0 + 0.5)))
    out[y, x, 2] = min(255, max(0, int(b * 255.0 + 0.5)))


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def smoothstep(s):
    return s * s * (3.0 - 2.0 * s)


def half_height_for(frame):
    s = frame / (N_FRAMES - 1)
    e = smoothstep(s)
    # exponential interpolation H0 -> H1
    return H0 * (H1 / H0) ** e


def max_iter_for(half_h):
    it = 220 + 120 * (LOG10_H0 - math.log10(half_h))
    return int(min(900, max(220, it)))


def load_watermark_font(size):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "Helvetica.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


_WM_FONT = load_watermark_font(30)


def add_watermark(frame_rgb):
    """Subtle semi-transparent 'QuantCoder' in the bottom corner."""
    img = Image.fromarray(frame_rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    text = "QuantCoder"
    bbox = draw.textbbox((0, 0), text, font=_WM_FONT)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    margin = 28
    pos = (WIDTH - tw - margin, HEIGHT - th - margin - 6)
    # faint shadow + faint text  (semi-transparent)
    draw.text((pos[0] + 1, pos[1] + 1), text, font=_WM_FONT, fill=(0, 0, 0, 70))
    draw.text(pos, text, font=_WM_FONT, fill=(255, 255, 255, 90))
    out = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(out)


# ----------------------------------------------------------------------------
# Render
# ----------------------------------------------------------------------------
def main():
    d_pal = cuda.to_device(PALETTE)
    d_out = cuda.device_array((HEIGHT, WIDTH, 3), dtype=np.uint8)
    host = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)

    tpb = (16, 16)
    bpg = ((WIDTH + tpb[0] - 1) // tpb[0], (HEIGHT + tpb[1] - 1) // tpb[1])

    writer = imageio.get_writer(
        OUT_PATH,
        fps=FPS,
        codec="libx264",
        format="FFMPEG",
        macro_block_size=None,        # keep exact 1080x1350
        output_params=["-crf", "22", "-preset", "medium", "-pix_fmt", "yuv420p"],
    )

    print(f"Rendering {N_FRAMES} frames @ {WIDTH}x{HEIGHT} ...")
    last = None
    for f in range(N_FRAMES):
        half_h = half_height_for(f)
        max_iter = max_iter_for(half_h)
        phase = f * 0.0016            # slow shimmer (~0.7 cycle over the clip)

        mandelbrot_kernel[bpg, tpb](
            d_out, WIDTH, HEIGHT, CX, CY, half_h, max_iter, phase, d_pal
        )
        d_out.copy_to_host(host)

        frame = add_watermark(host)
        writer.append_data(frame)
        last = frame

        if f % 25 == 0 or f == N_FRAMES - 1:
            print(f"  frame {f:3d}/{N_FRAMES}  half_h={half_h:.3e}  "
                  f"max_iter={max_iter}  zoom=x{H0/half_h:,.0f}")

    # Hold on the final frame
    hold_frames = int(round(HOLD_SECONDS * FPS))
    for _ in range(hold_frames):
        writer.append_data(last)
    print(f"  + {hold_frames} hold frames ({HOLD_SECONDS}s)")

    writer.close()
    print(f"Done -> {OUT_PATH}")


if __name__ == "__main__":
    main()
