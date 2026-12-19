"""Genera un código QR local para el enlace HTTPS de EcoSort Feria."""

import argparse
from pathlib import Path

import qrcode
from PIL import Image, ImageDraw, ImageFont


def _font(size):
    for candidate in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def generar_qr(url, output_path="qr_feria.png"):
    value = str(url).strip()
    if not value.startswith("https://"):
        raise ValueError("El enlace del QR debe comenzar con https://.")
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=12,
        border=4,
    )
    qr.add_data(value)
    qr.make(fit=True)
    qr_image = qr.make_image(fill_color="#123d32", back_color="white").convert("RGB")

    caption = "Escanea y recicla bien"
    font = _font(28)
    scratch = Image.new("RGB", (1, 1), "white")
    bounds = ImageDraw.Draw(scratch).textbbox((0, 0), caption, font=font)
    caption_height = bounds[3] - bounds[1]
    margin = 24
    canvas = Image.new(
        "RGB",
        (qr_image.width, qr_image.height + caption_height + margin * 2),
        "white",
    )
    canvas.paste(qr_image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    caption_width = draw.textbbox((0, 0), caption, font=font)[2]
    draw.text(
        ((canvas.width - caption_width) // 2, qr_image.height + margin),
        caption,
        fill="#123d32",
        font=font,
    )
    path = Path(output_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Genera el QR de EcoSort Feria")
    parser.add_argument("url", help="Enlace HTTPS público de la página móvil")
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent / "qr_feria.png"),
        help="Ruta del PNG que se generará.",
    )
    args = parser.parse_args(argv)
    try:
        path = generar_qr(args.url, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"QR guardado en: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
