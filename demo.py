"""Dither a gradient and a shape to two levels, and measure what each method kept."""
import numpy as np

from dither import floyd_steinberg, mse, ordered, quantize


def test_image(size=64):
    ys, xs = np.mgrid[0:size, 0:size]
    gradient = xs / (size - 1) * 255
    circle = 255 * (((ys - 32) ** 2 + (xs - 32) ** 2) < 20 ** 2)
    return np.clip(0.65 * gradient + 0.35 * circle, 0, 255)


image = test_image()
methods = {"nearest rounding": quantize(image),
           "floyd-steinberg": floyd_steinberg(image),
           "ordered 4x4": ordered(image)}

print(f"{'method':18} {'MSE vs source':>14} {'block-mean error':>18} {'white pixels':>13}")
blocks = image.reshape(8, 8, 8, 8).mean(axis=(1, 3))
for name, result in methods.items():
    block_error = np.abs(result.reshape(8, 8, 8, 8).mean(axis=(1, 3)) - blocks).mean()
    white = int((result == 255).sum())
    print(f"{name:18} {mse(image, result):14.1f} {block_error:18.2f} {white:13d}")

print()
print("a single row through the middle, values rounded:")
print("  source:   " + " ".join(f"{value:3.0f}" for value in image[32, 24:40]))
for name, result in methods.items():
    print(f"  {name[:9]:9}: " + " ".join(f"{value:3.0f}" for value in result[32, 24:40]))

print()
print("four levels instead of two:")
for name, function in (("nearest", quantize), ("floyd-steinberg", floyd_steinberg), ("ordered", ordered)):
    result = function(image, levels=4)
    print(f"  {name:16} MSE {mse(image, result):7.2f}, levels used {len(np.unique(result))}")
