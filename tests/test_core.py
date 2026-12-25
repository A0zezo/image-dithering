import numpy as np
import pytest

from dither import floyd_steinberg, mse, ordered, quantize


def gradient(size=32):
    return np.tile(np.linspace(0, 255, size), (size, 1))


def test_quantize_keeps_the_extremes():
    image = np.array([[0.0, 255.0], [127.0, 128.0]])
    result = quantize(image)
    assert result[0, 0] == 0 and result[0, 1] == 255
    assert set(np.unique(result)) <= {0.0, 255.0}


def test_floyd_steinberg_preserves_local_mean():
    image = gradient()
    dithered = floyd_steinberg(image)
    naive = quantize(image)
    # compare block averages with the source: diffusion should track it, rounding should not
    def block_error(candidate):
        blocks = candidate.reshape(4, 8, 4, 8).mean(axis=(1, 3))
        source = image.reshape(4, 8, 4, 8).mean(axis=(1, 3))
        return np.abs(blocks - source).mean()
    assert block_error(dithered) < block_error(naive) / 2


def test_floyd_steinberg_output_has_only_two_levels():
    result = floyd_steinberg(gradient())
    assert set(np.unique(result)) <= {0.0, 255.0}
    assert result.min() >= 0 and result.max() <= 255


def test_constant_images_are_unchanged():
    for value in (0.0, 255.0):
        image = np.full((8, 8), value)
        assert np.allclose(floyd_steinberg(image), value)
        assert np.allclose(ordered(image), value)


def test_ordered_dither_produces_a_mix_on_mid_grey():
    image = np.full((16, 16), 128.0)
    result = ordered(image)
    white = (result == 255).sum()
    assert 90 <= white <= 170          # about half, with the Bayer pattern deciding which


def test_more_levels_reduce_error():
    image = gradient()
    assert mse(image, quantize(image, levels=4)) < mse(image, quantize(image, levels=2))


def test_validation():
    with pytest.raises(ValueError):
        floyd_steinberg(np.zeros((3, 3, 3)))
    with pytest.raises(ValueError):
        quantize(np.full((2, 2), 300.0))
    with pytest.raises(ValueError):
        ordered(np.zeros((4, 4)), levels=1)
    with pytest.raises(ValueError):
        ordered(np.zeros((4, 4)), matrix_size=8)
    with pytest.raises(ValueError):
        mse(np.zeros((2, 2)), np.zeros((3, 3)))
