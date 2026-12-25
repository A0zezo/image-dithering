# image-dithering

Dithering a greyscale image down to two or four levels: Floyd-Steinberg error diffusion, a 4x4 Bayer ordered dither, and plain nearest-level rounding as the baseline. The demo measures both per-pixel error and local average error, which point in opposite directions.

## Layout

```
dither/core.py       floyd_steinberg, ordered, quantize, mse
tests/test_core.py   7 tests
demo.py              the run below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
method              MSE vs source   block-mean error  white pixels
nearest rounding           6740.6              63.19          2124
floyd-steinberg           11672.6               3.22          1763
ordered 4x4               11819.6               2.63          1770

a single row through the middle, values rounded:
  source:   152 155 158 160 163 166 168 171 173 176 179 181 184 187 189 192
  nearest r: 255 255 255 255 255 255 255 255 255 255 255 255 255 255 255 255
  floyd-ste:   0 255 255   0 255 255   0 255 255 255   0 255 255 255 255 255
  ordered 4:   0 255   0 255   0 255   0 255   0 255   0 255   0 255   0 255

four levels instead of two:
  nearest          MSE  607.05, levels used 4
  floyd-steinberg  MSE 1173.45, levels used 4
  ordered          MSE 1189.18, levels used 4
```

`python -m pytest -q`:

```
.......                                                                  [100%]
7 passed in 0.04s
```

## What the numbers say

- Per-pixel MSE against the source at two levels: nearest 6740.6, Floyd-Steinberg 11672.6, ordered 11819.6. Dithering is worse per pixel, by design.
- Block-mean error over 8x8 blocks: nearest 63.19, Floyd-Steinberg 3.22, ordered 2.63. That is what the noise buys: the local average is nearly the original.
- A row through the middle shows it plainly: rounding turns 152 to 192 into sixteen 255s, while diffusion and the Bayer matrix alternate.
- At four levels, nearest has the lowest MSE again (607 against 1173 and 1189), and all three use exactly four levels.

## Limits

- Greyscale 2D arrays only, and the ordered dither is fixed at the 4x4 Bayer matrix. 8x8 and blue-noise masks are not implemented.
- Floyd-Steinberg is serpentine, which reduces the directional worm artefacts, but the error kernel is the classic one and there is no option to change it.
- Only uniform quantisation between levels. Palette selection for colour images is a different problem and is absent.
- `mse` is a blunt measure here: it ranks the methods opposite to how they look, which the demo shows rather than hides. There is no perceptual metric.
- The Python loop makes Floyd-Steinberg slow on large images; the ordered method is vectorised and much faster.
