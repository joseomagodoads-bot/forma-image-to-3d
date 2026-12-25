"""Regression: route compound subjects away from the raw volume; keep real gaps."""
from pathlib import Path
import sys
import tempfile

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from mask_image import segment
from reconstruct import recover

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    explicit = Image.new('L', (120, 120))
    pen = ImageDraw.Draw(explicit)
    pen.rectangle((20, 20, 100, 100), fill=255)
    pen.rectangle((89, 52, 100, 66), fill=0)
    image = Image.new('RGBA', explicit.size, (0, 0, 0, 255))
    image.paste((232, 194, 42, 255), (0, 0, 120, 120), explicit)
    ImageDraw.Draw(image).rectangle((46, 40, 50, 57), fill=(0, 0, 0, 255))
    sample = folder / 'sample.png'
    image.save(sample)
    raw, _ = segment(image)
    corrected, _ = segment(image, explicit)
    assert not raw[46, 48] and corrected[46, 48]  # Printed ink.
    assert not raw[55, 95] and not corrected[55, 95]  # Real gap.
    try:
        recover(sample, folder / 'wrong', subject_category='portrait')
    except ValueError as exc:
        assert 'layered visual plan' in str(exc)
        assert not (folder / 'wrong').exists()
    else:
        raise AssertionError('A portrait must not silently become a one-volume result.')
    mask_path = folder / 'mask.png'
    explicit.save(mask_path)
    report = recover(sample, folder / 'diagnostic', mask=mask_path,
                     samples=48, subject_category='portrait', draft_only=True)
    assert report['draft_only'] and report['subject_category'] == 'portrait'
    assert (folder / 'diagnostic' / 'model.glb').is_file()
print('Fidelity gate: printed mark, genuine gap, compound rejection and explicit diagnostic passed.')
