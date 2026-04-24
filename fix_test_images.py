from pathlib import Path

from PIL import Image, ImageOps

INPUT_DIR = Path('test_images')
KEEP_STEMS = [f'digit_{i}' for i in range(10)] + [f'new_digit_{i}' for i in range(10)]
OUTPUT_SIZE = (28, 28)


def preprocess_image(img):
    img = img.convert('L')
    img = img.resize(OUTPUT_SIZE, Image.LANCZOS)
    img = ImageOps.invert(img)
    return img


def main():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Directory not found: {INPUT_DIR}")

    png_files = sorted(INPUT_DIR.glob('*.png'))
    if not png_files:
        print('No PNG files found in', INPUT_DIR)
        return

    print(f'Processing {len(png_files)} PNG files in {INPUT_DIR}')

    kept = set()
    for path in png_files:
        if path.stem in KEEP_STEMS:
            with Image.open(path) as img:
                img = preprocess_image(img)
                img.save(path)
            kept.add(path.name)
            print(f'Kept and converted: {path.name}')
        else:
            path.unlink()
            print(f'Deleted: {path.name}')

    expected = {f'digit_{i}.png' for i in range(10)} | {f'new_digit_{i}.png' for i in range(10)}
    missing = expected - kept
    if missing:
        print(f'Warning: missing expected files: {sorted(missing)}')

    print('Done. Only 0-9 twice remain with black background and white digits.')


if __name__ == '__main__':
    main()
