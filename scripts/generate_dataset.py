import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps


def make_synthetic_image(width: int = 3840, height: int = 2160, seed: int = 42) -> Image.Image:
    """Genera una imagen RGB con bordes nitidos, gradientes y texturas para pruebas."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    r = 255.0 * (0.15 + 0.70 * x)
    g = 255.0 * (0.15 + 0.70 * y)
    b = 255.0 * (0.85 - 0.65 * (0.5 * x + 0.5 * y))

    yy = np.arange(height, dtype=np.int32)[:, None]
    xx = np.arange(width, dtype=np.int32)[None, :]

    tile = max(8, width // 120)
    mask_tl = (y < 0.5) & (x < 0.5)
    checker = (((xx // tile) + (yy // tile)) % 2).astype(np.float32) * 255.0
    r = np.where(mask_tl, checker, r)
    g = np.where(mask_tl, checker, g)
    b = np.where(mask_tl, checker, b)

    dx = (x - 0.72) * (width / height)
    dy = y - 0.50
    dist = np.sqrt(dx * dx + dy * dy)
    mask_rings = dist < 0.30
    rings = 127.5 + 127.5 * np.sin(dist * 140.0)
    r = np.where(mask_rings, rings, r)
    g = np.where(mask_rings, 255.0 - rings * 0.6, g)
    b = np.where(mask_rings, rings * 0.8, b)

    mask_bl = (y >= 0.55) & (x < 0.45)
    stripes = (((xx + yy) // max(4, tile // 2)) % 2).astype(np.float32)
    r = np.where(mask_bl, 40.0 + 190.0 * stripes, r)
    g = np.where(mask_bl, 200.0 - 150.0 * stripes, g)
    b = np.where(mask_bl, 220.0 * stripes, b)

    noise = rng.normal(0.0, 4.0, size=(height, width)).astype(np.float32)
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[..., 0] = np.clip(r + noise, 0, 255).astype(np.uint8)
    img[..., 1] = np.clip(g + noise, 0, 255).astype(np.uint8)
    img[..., 2] = np.clip(b + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(img)


def resize_cover_rgb(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Redimensiona manteniendo proporcion y recorta al centro sin deformar."""
    img = img.convert("RGB")
    src_w, src_h = img.size
    if (src_w, src_h) == (target_w, target_h):
        return img.copy()

    scale = max(target_w / src_w, target_h / src_h)
    new_w = max(target_w, round(src_w * scale))
    new_h = max(target_h, round(src_h * scale))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


def find_source_image(data_dir: Path, explicit_path: str | None) -> Path | None:
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"No existe la imagen indicada: {p}")
        return p

    exts = {".jpg", ".jpeg", ".png"}
    candidates = [
        p for p in sorted(data_dir.iterdir())
        if p.is_file() and p.suffix.lower() in exts and not p.name.startswith("bench_")
    ]
    return candidates[0] if candidates else None


def save_png(img: Image.Image, path: Path) -> None:
    img.save(path, format="PNG", compress_level=3)
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"  [OK] {path} ({img.size[0]}x{img.size[1]}, {size_mb:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera imagenes estandar y lotes en data/ para benchmarking.")
    parser.add_argument("--input", type=str, default=None, help="Imagen fuente opcional (.jpg/.png).")
    parser.add_argument("--output-dir", type=str, default="data", help="Carpeta de salida (por defecto: data).")
    parser.add_argument("--batch", type=int, default=0, help="Numero de imagenes 1080p extra para pruebas por lote.")
    parser.add_argument("--seed", type=int, default=42, help="Semilla para la imagen sintetica.")
    parser.add_argument("--synthetic", action="store_true", help="Fuerza usar la imagen sintetica aunque haya fotos en data/.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_path = None if args.synthetic else find_source_image(out_dir, args.input)
    if src_path is not None:
        print(f"Usando imagen base real: {src_path}")
        base_img = Image.open(src_path).convert("RGB")
    else:
        print("No se encontro imagen real (o se indico --synthetic). Generando base sintetica 3840x2160...")
        base_img = make_synthetic_image(3840, 2160, seed=args.seed)

    targets = [
        ("bench_1080p.png", 1920, 1080),
        ("bench_4k.png", 3840, 2160),
        ("bench_8k.png", 7680, 4320),
    ]
    print("Generando resoluciones estandar:")
    for filename, w, h in targets:
        img_resized = resize_cover_rgb(base_img, w, h)
        save_png(img_resized, out_dir / filename)

    if args.batch > 0:
        batch_dir = out_dir / "batch_1080p"
        batch_dir.mkdir(parents=True, exist_ok=True)
        print(f"Generando lote de {args.batch} imagenes 1080p en {batch_dir}:")
        base_1080 = resize_cover_rgb(base_img, 1920, 1080)
        base_arr = np.asarray(base_1080)

        for i in range(args.batch):
            if i == 0:
                variant = base_1080
            else:
                shifted = np.roll(base_arr, shift=(i * 37, i * 61), axis=(0, 1))
                variant = Image.fromarray(shifted)
                if i % 2 == 1:
                    variant = ImageOps.mirror(variant)
                if i % 3 == 0:
                    variant = ImageOps.flip(variant)
            save_png(variant, batch_dir / f"img_{i:02d}.png")

    print("Dataset listo.")


if __name__ == "__main__":
    main()