"""Shortcuts that must not change any result: round morphology, measuring an image once, the border and side checks."""
import cv2
import numpy as np
import pytest

from aksara_ocr import measure, pipeline
from aksara_ocr.recognizer import background_is_bright, ink_box


def noise(h, w, seed=0):
    a = np.random.default_rng(seed).integers(0, 256, (h, w), np.uint8)
    return cv2.normalize(cv2.GaussianBlur(a, (0, 0), 1.5), None, 0, 255, cv2.NORM_MINMAX)


@pytest.mark.parametrize("op", [cv2.MORPH_OPEN, cv2.MORPH_CLOSE])
@pytest.mark.parametrize("k", [3, 9, 15, 27, 31, 45, 61])
def test_round_morphology_is_that_of_opencv(op, k):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    for shape in ((90, 140), (30, 200), (25, 20)):  # also images smaller than the kernel
        img = noise(*shape, seed=k)
        assert np.array_equal(measure.round_morphology(img, op, k), cv2.morphologyEx(img, op, kernel))


def test_an_image_is_measured_once_while_remembering():
    calls = []

    @measure.per_image
    def f(img, extra=0):
        calls.append(extra)
        return img.sum() + extra
    a = noise(20, 30)
    f(a), f(a)
    assert len(calls) == 2
    with measure.remember():
        assert f(a) == f(a) == a.sum()
        assert f(a, 1) == a.sum() + 1  # other arguments, another answer
        assert f(a[2:]) == a[2:].sum() and f(a[:, 2:]) == a[:, 2:].sum()  # a part is another image
        with measure.remember():
            f(a)
        f(a)  # an inner block does not forget
        assert len(calls) == 6
    f(a)
    assert len(calls) == 7


def test_new_images_are_not_mistaken_for_freed_ones():
    """Memory of a freed image is used again; the answer about the old one must not come with it."""
    with measure.remember():
        for k in range(50):
            assert background_is_bright(np.full((64, 64), 5 * k, np.uint8)) == (5 * k > 128)


def test_nothing_is_remembered_after_an_image_is_read():
    with pytest.raises(ValueError):
        pipeline.ocr_image(noise(40, 60), set_key="no such set")
    assert measure._local.known is None


@pytest.mark.parametrize("shape", [(10, 300), (300, 10), (3, 3), (41, 41), (120, 500)])
def test_border_brightness(shape):
    for seed in range(20):
        img = (noise(*shape, seed) * 0.8 + 2.5 * seed).astype(np.uint8)
        h, w = shape
        sh, sw = (min(max(int(np.ceil(v * 0.05)), 2), 20) for v in shape)
        mask = np.zeros(shape, bool)
        mask[:sh] = mask[h - sh:] = mask[:, :sw] = mask[:, w - sw:] = True
        assert background_is_bright(img) == (float(img[mask].mean()) > 128.0)


def test_ink_box_has_a_rim_inside_the_image():
    img = np.full((50, 100), 255, np.uint8)
    assert ink_box(img) is None
    img[2:30, 20:60] = 0
    binary, *box = ink_box(img)
    assert box == [16, 0, 64, 34] and binary[10, 30] == 255 and binary[40, 5] == 0


def test_a_transparent_png_and_a_jpeg_are_read_in_grey():
    import base64
    img = np.zeros((20, 30, 4), np.uint8)
    img[5:10, 5:10] = (0, 0, 0, 255)
    as_url = lambda ext, a: "data:image/x;base64," + base64.b64encode(cv2.imencode(ext, a)[1]).decode()  # noqa: E731
    got = pipeline.decode_image(as_url(".png", img))
    assert got[0, 0] == 255 and got[7, 7] == 0
    photo = cv2.merge([noise(40, 50, s) for s in range(3)])
    raw = cv2.imencode(".jpg", photo)[1]
    assert np.array_equal(pipeline.decode_image(as_url(".jpg", photo)), cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE))
    with pytest.raises(ValueError):
        pipeline.decode_image("data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8nothing").decode())
