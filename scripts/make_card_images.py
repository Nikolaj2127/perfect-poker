"""Draw the card images in assets/simpleCards.

The deck has four colours, one per suit, so suits are easy to tell apart at a
glance: green clubs, black spades, blue hearts and red diamonds.

Usage: python scripts/make_card_images.py [path/to/DejaVuSans-Bold.ttf]
Needs Pillow and a font with the suit symbols (DejaVu Sans has them).
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 242, 340
SCALE = 3  # draw large, then shrink, for smooth edges
RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
SUITS = {
    "clubs": ("\u2663", (31, 138, 59)),
    "spades": ("\u2660", (29, 29, 31)),
    "hearts": ("\u2665", (31, 95, 191)),
    "diamonds": ("\u2666", (200, 16, 46)),
}
OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "simpleCards")
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/Library/Fonts/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/DejaVuSans-Bold.ttf",
]


def font_path() -> str:
    paths = sys.argv[1:2] + FONT_CANDIDATES
    for path in paths:
        if os.path.exists(path):
            return path
    sys.exit("No DejaVu Sans Bold font found; pass its path as the first argument.")


def blank(fill):
    w, h = WIDTH * SCALE, HEIGHT * SCALE
    image = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(
        [SCALE, SCALE, w - SCALE - 1, h - SCALE - 1],
        radius=18 * SCALE, fill=fill, outline=(170, 170, 170), width=2 * SCALE,
    )
    return image, draw


def save(image, *parts):
    path = os.path.join(OUT, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    image.resize((WIDTH, HEIGHT), Image.LANCZOS).save(path)


def face(rank, symbol, colour, font_file):
    image, draw = blank((255, 255, 255))
    corner = ImageFont.truetype(font_file, 44 * SCALE)
    corner_suit = ImageFont.truetype(font_file, 38 * SCALE)
    centre = ImageFont.truetype(font_file, 120 * SCALE)
    x, y = 18 * SCALE, 12 * SCALE
    draw.text((x, y), rank, font=corner, fill=colour)
    draw.text((x + 2 * SCALE, y + 50 * SCALE), symbol, font=corner_suit, fill=colour)
    # The same corner, turned upside down, in the bottom right.
    corner_image = image.crop((0, 0, 90 * SCALE, 110 * SCALE)).rotate(180)
    image.paste(corner_image, ((WIDTH - 90) * SCALE, (HEIGHT - 110) * SCALE), corner_image)
    draw.text((WIDTH * SCALE // 2, HEIGHT * SCALE // 2), symbol, font=centre,
              fill=colour, anchor="mm")
    return image


def back():
    image, draw = blank((236, 241, 248))
    inset = 16 * SCALE
    w, h = WIDTH * SCALE, HEIGHT * SCALE
    draw.rounded_rectangle([inset, inset, w - inset, h - inset], radius=10 * SCALE,
                           outline=(31, 95, 191), width=3 * SCALE)
    step = 22 * SCALE
    for offset in range(-h, w, step):
        draw.line([(offset + inset, h - inset), (offset + h, inset)],
                  fill=(205, 216, 235), width=2 * SCALE)
    draw.rounded_rectangle([inset, inset, w - inset, h - inset], radius=10 * SCALE,
                           outline=(31, 95, 191), width=3 * SCALE)
    # Keep the pattern inside the frame.
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([inset, inset, w - inset, h - inset],
                                           radius=10 * SCALE, fill=255)
    framed, _ = blank((236, 241, 248))
    framed.paste(image, (0, 0), mask)
    ImageDraw.Draw(framed).rounded_rectangle([inset, inset, w - inset, h - inset],
                                             radius=10 * SCALE, outline=(31, 95, 191),
                                             width=3 * SCALE)
    return framed


def main():
    font_file = font_path()
    for suit, (symbol, colour) in SUITS.items():
        for rank in RANKS:
            save(face(rank, symbol, colour, font_file), "face", f"{suit}_{rank}.png")
    save(back(), "back", "back_light.png")
    print(f"Wrote 53 card images to {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
