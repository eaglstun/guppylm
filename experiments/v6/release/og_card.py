# Builds web/art/og-card.jpg (the Open Graph share card) from the room art.
# python3 og_card.py web/art out.png && magick out.png -quality 88 -strip web/art/og-card.jpg
import sys
from PIL import Image, ImageDraw, ImageFont
art, out = sys.argv[1], sys.argv[2]
W, H = 1200, 630
BG, INK, WOOD, WOODD, SIGN, MUTED = "#fbf6ea", "#2a2622", "#d9b77c", "#a9824a", "#3b2a12", "#6f665c"
img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)
def font(size, weight):
    f = ImageFont.truetype("/System/Library/Fonts/SFNSRounded.ttf", size)
    try: f.set_variation_by_axes([weight])
    except Exception: pass
    return f
# sign, drawn level then rotated -1.5deg like the h1
title = "The Aquarium"
tf = font(76, 800)
tw = d.textbbox((0, 0), title, font=tf)
w, h = tw[2] - tw[0] + 80, tw[3] - tw[1] + 44
sign = Image.new("RGBA", (w + 20, h + 20), (0, 0, 0, 0))
sd = ImageDraw.Draw(sign)
sd.rounded_rectangle((4, 10, w + 4, h + 10), 18, fill=WOODD, outline=INK, width=4)
sd.rounded_rectangle((4, 4, w + 4, h + 4), 18, fill=WOOD, outline=INK, width=4)
sd.text((44 - tw[0], 24 - tw[1]), title, font=tf, fill=SIGN)
sign = sign.rotate(1.5, resample=Image.BICUBIC, expand=True)
img.paste(sign, ((W - sign.width) // 2, 34), sign)
# five rooms
names = ["goldfish", "octopus", "narwhal", "seahorse", "hermit_crab"]
S, G = 200, 22
x0 = (W - (len(names) * S + (len(names) - 1) * G)) // 2
y0 = 200
for i, n in enumerate(names):
    r = Image.open(f"{art}/room-{n}.webp").convert("RGB").resize((S, S), Image.LANCZOS)
    x = x0 + i * (S + G)
    d.rounded_rectangle((x - 3, y0 - 3, x + S + 3, y0 + S + 3), 10, fill=INK)
    img.paste(r, (x, y0))
# tagline
for text, size, wt, color, y in [
    ("Nineteen sea creatures share one tiny model", 40, 700, INK, 452),
    ("running entirely in your browser.", 40, 700, INK, 500),
    ("Aquarium v6 · 9.1M parameters · no server", 26, 600, MUTED, 566),
]:
    f = font(size, wt)
    bw = d.textlength(text, font=f)
    d.text(((W - bw) / 2, y), text, font=f, fill=color)
img.save(out, optimize=True)
