"""Load MNIST IDX files, summarize dataset stats, and visually compare downsampled digits."""

import struct
from collections import Counter
from pathlib import Path

from PIL import Image

ARCHIVE_DIR = Path(__file__).parent / "archive"
ASCII_RAMP = " .:-=+*#%@"


def load_idx_images(path: Path, limit: int | None = None) -> tuple[int, int, int, list[list[list[int]]]]:
    """Read an idx3-ubyte file and return (count, rows, cols, images)."""
    with path.open("rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Unexpected magic number {magic} in {path} (expected 2051)")

        to_read = count if limit is None else min(count, limit)
        image_size = rows * cols
        raw = f.read(to_read * image_size)

    images: list[list[list[int]]] = []
    for i in range(to_read):
        start = i * image_size
        pixels = raw[start : start + image_size]
        grid = [list(pixels[r * cols : (r + 1) * cols]) for r in range(rows)]
        images.append(grid)

    return count, rows, cols, images


def load_idx_labels(path: Path, limit: int | None = None) -> tuple[int, list[int]]:
    """Read an idx1-ubyte file and return (count, labels)."""
    with path.open("rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected magic number {magic} in {path} (expected 2049)")

        to_read = count if limit is None else min(count, limit)
        labels = list(f.read(to_read))

    return count, labels


def downsample(image: list[list[int]], block_size: int) -> list[list[float]]:
    """Downsample a 2D image by averaging non-overlapping block_size x block_size blocks."""
    rows = len(image)
    cols = len(image[0])
    if rows % block_size != 0 or cols % block_size != 0:
        raise ValueError(f"Image shape ({rows}x{cols}) is not divisible by {block_size}")

    out_rows = rows // block_size
    out_cols = cols // block_size
    area = block_size * block_size

    result: list[list[float]] = []
    for r in range(out_rows):
        row_vals: list[float] = []
        for c in range(out_cols):
            total = 0
            for dr in range(block_size):
                for dc in range(block_size):
                    total += image[r * block_size + dr][c * block_size + dc]
            row_vals.append(total / area)
        result.append(row_vals)
    return result


def to_ascii_lines(image: list[list[int]] | list[list[float]]) -> list[str]:
    """Convert a 2D pixel grid (0..255) into ASCII-art lines."""
    max_idx = len(ASCII_RAMP) - 1
    lines: list[str] = []
    for row in image:
        chars = [ASCII_RAMP[min(max_idx, int(val / 255 * max_idx + 0.5))] for val in row]
        lines.append("".join(chars))
    return lines


def save_jpg(grid: list[list[int]] | list[list[float]], path: Path, preview_size: int = 140) -> None:
    """Save a 2D grayscale grid as a JPG, upscaled with nearest-neighbor for easy viewing."""
    h, w = len(grid), len(grid[0])
    img = Image.new("L", (w, h))
    img.putdata([int(round(px)) for row in grid for px in row])
    img.resize((preview_size, preview_size), Image.Resampling.NEAREST).save(path, format="JPEG", quality=95)


def main() -> None:
    train_img_count, rows, cols, train_images = load_idx_images(ARCHIVE_DIR / "train-images.idx3-ubyte")
    train_lbl_count, train_labels = load_idx_labels(ARCHIVE_DIR / "train-labels.idx1-ubyte")
    test_img_count, _, _, _ = load_idx_images(ARCHIVE_DIR / "t10k-images.idx3-ubyte", limit=0)
    test_lbl_count, _ = load_idx_labels(ARCHIVE_DIR / "t10k-labels.idx1-ubyte", limit=0)

    print("=== MNIST Dataset Summary ===")
    print(f"Train: {train_img_count} images ({rows}x{cols}), {train_lbl_count} labels")
    print(f"Test:  {test_img_count} images ({rows}x{cols}), {test_lbl_count} labels")

    all_pixels = [px for img in train_images[:1000] for row in img for px in row]
    print(f"Pixel range (first 1000 train images): min={min(all_pixels)}, max={max(all_pixels)}")

    counts = Counter(train_labels)
    print("Train label distribution:")
    for digit in range(10):
        print(f"  {digit}: {counts[digit]}")

    samples_dir = Path(__file__).parent / "samples"
    samples_dir.mkdir(exist_ok=True)

    # Show first 3 training samples at 28x28, 14x14, and 7x7 and save JPGs for first 5
    for idx in range(5):
        img28 = train_images[idx]
        img14 = downsample(img28, 2)
        img7 = downsample(img28, 4)
        label = train_labels[idx]

        save_jpg(img28, samples_dir / f"sample_{idx}_label_{label}_28x28.jpg")
        save_jpg(img14, samples_dir / f"sample_{idx}_label_{label}_14x14.jpg")
        save_jpg(img7, samples_dir / f"sample_{idx}_label_{label}_7x7.jpg")

        if idx < 3:
            print(f"\n=== Sample #{idx} | Label: {label} ===")
            print("--- 28x28 (784 inputs) ---")
            print("\n".join(to_ascii_lines(img28)))
            print("--- 14x14 (196 inputs) ---")
            print("\n".join(to_ascii_lines(img14)))
            print("--- 7x7 (49 inputs) ---")
            print("\n".join(to_ascii_lines(img7)))

    print(f"\nSaved 15 sample JPGs to {samples_dir}")


if __name__ == "__main__":
    main()
