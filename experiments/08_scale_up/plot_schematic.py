"""Schematic of the simulator for the talk: the model (trunk and head) and the loop through the
matching engine. Writes figures/schematic.svg; render to PNG with
    inkscape figures/schematic.svg --export-type=png --export-filename=figures/schematic.png --export-width=3328
Facts drawn here come from lobzip/nn/model.py (inputs, trunk, head), lobzip/nn/tokens2.py (the 23
slots and their order) and lobzip/nn/api2.py (the sampling loop)."""
from pathlib import Path

W, H = 1664, 548
INK, BLUE, GRAY, LIGHT = "#111111", "#1F5FC4", "#6B7280", "#F3F4F6"
BLUEFILL = "#EEF3FC"
out = []
add = out.append


def box(x, y, w, h, stroke=INK, fill="#FFFFFF", dash=False, sw=2, rx=6):
    d = ' stroke-dasharray="7 6"' if dash else ""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')


def text(x, y, s, size=22, weight=400, fill=INK, anchor="middle", spacing=None):
    sp = f' letter-spacing="{spacing}"' if spacing else ""
    add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{sp}>{s}</text>')


def sub(base, s, size=15):
    return f'{base}<tspan dy="6" font-size="{size}">{s}</tspan><tspan dy="-6"> </tspan>'


def arrow(x1, y1, x2, y2, color=INK, head=True, dash=False, sw=2):
    m = f' marker-end="url(#h{"b" if color == BLUE else "g" if color == GRAY else "k"})"' if head else ""
    d = ' stroke-dasharray="7 6"' if dash else ""
    add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{m}{d}/>')


add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
    f'font-family="Arial, Helvetica, Liberation Sans, sans-serif">')
add('<defs>')
for k, c in (("k", INK), ("b", BLUE), ("g", GRAY)):
    add(f'<marker id="h{k}" orient="auto" markerWidth="6" markerHeight="6" refX="5" refY="3" '
        f'markerUnits="strokeWidth"><path d="M0 0 L6 3 L0 6 Z" fill="{c}"/></marker>')
add('</defs>')
add(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')

# ---- section labels
text(30, 26, "LEARNED: ONE NETWORK, 7.6 TO 413 MILLION PARAMETERS", 19, 700, BLUE, "start", 1)
text(1400, 26, "NOT LEARNED", 19, 700, GRAY, "start", 1)

# ---- trunk
TX, TY, TW, TH = 30, 48, 630, 120
box(TX, TY, TW, TH, BLUE, BLUEFILL)
text(TX + TW / 2, TY + 54, "Causal transformer", 28, 700)
text(TX + TW / 2, TY + 90, "one position per message, looking only backwards", 21, 400, "#333333")

# ---- input tiles: (previous message, book before the next message)
TILE_W, M_Y, B_Y, T_H = 110, 250, 308, 50
tiles = [(95, "t−N+1"), (285, "t−2"), (425, "t−1"), (565, "t")]
for cx, lab in tiles:
    x = cx - TILE_W / 2
    box(x, M_Y, TILE_W, T_H)
    text(cx, M_Y + 32, sub("m", lab), 22)
    box(x, B_Y, TILE_W, T_H, INK, LIGHT)
    text(cx, B_Y + 32, sub("B", lab), 22)
    arrow(cx, M_Y - 2, cx, TY + TH + 3)
text(190, 312, "…", 30, 700, GRAY)
# the position that the loop will append
NX = 730
box(NX - TILE_W / 2, M_Y, TILE_W, T_H, GRAY, "#FFFFFF", dash=True)
text(NX, M_Y + 32, sub("m", "t+1"), 22, 400, GRAY)
box(NX - TILE_W / 2, B_Y, TILE_W, T_H, GRAY, "#FFFFFF", dash=True)
text(NX, B_Y + 32, sub("B", "t+1"), 22, 400, GRAY)

# ---- legend under the tiles
text(40, 402, '<tspan font-weight="700">m</tspan>  previous message: its 23 slots, embedded and summed', 21, 400, "#333333", "start")
text(40, 434, '<tspan font-weight="700">B</tspan>  book before the next message, and the time of day', 21, 400, "#333333", "start")
text(40, 466, '<tspan font-weight="700">N</tspan>  window: the last 128 to 8,192 messages', 21, 400, "#333333", "start")

# ---- head
HX, HY, HW, HH = 800, 48, 490, 200
box(HX, HY, HW, HH, BLUE, BLUEFILL)
text(HX + HW / 2, HY + 38, "Autoregressive head", 28, 700)
text(HX + HW / 2, HY + 68, "the 23 slots of the next message, one after another", 20, 400, "#333333")
names = [("Type", 1), ("Time", 3), ("Side", 1), ("Order", 7), ("Size", 3), ("Price", 6), ("Other", 2)]
CW, CG, CY, CH = 58, 12, HY + 86, 44
cx0 = HX + (HW - (7 * CW + 6 * CG)) / 2
for i, (nm, k) in enumerate(names):
    x = cx0 + i * (CW + CG)
    box(x, CY, CW, CH, BLUE, "#FFFFFF", sw=1.5, rx=4)
    text(x + CW / 2, CY + 29, nm, 19)
    text(x + CW / 2, CY + CH + 24, str(k), 18, 400, GRAY)
    if i < 6:
        add(f'<path d="M{x + CW + 2} {CY + CH / 2 - 5} L{x + CW + CG - 2} {CY + CH / 2} L{x + CW + 2} {CY + CH / 2 + 5} Z" fill="{BLUE}"/>')
text(HX + HW / 2, HY + HH - 14, "slots per group; each slot sees h and the slots before it", 18, 400, GRAY)

# an example of one message, under the head
text(HX + HW / 2, HY + HH + 44, "Example: an add, 0.8 ms after the last message,", 20, 400, "#333333")
text(HX + HW / 2, HY + HH + 72, "to buy 100 shares one tick below the best bid", 20, 400, "#333333")

# trunk -> head
arrow(TX + TW + 2, 108, HX - 3, 108, BLUE)
text((TX + TW + HX) / 2, 96, sub("h", "t"), 22, 400, BLUE)

# ---- right column: message, engine, book
RX, RW = 1400, 240
RC = RX + RW / 2
box(RX, 48, RW, 80)
text(RC, 82, "Next message", 26, 700)
text(RC, 112, sub("m", "t+1"), 21, 400, "#333333")
arrow(HX + HW + 2, 88, RX - 3, 88)
text((HX + HW + RX) / 2, 76, "sample", 20, 400, "#333333")

box(RX, 178, RW, 100)
text(RC, 220, "Matching engine", 26, 700)
text(RC, 252, "ordinary exchange rules", 19, 400, "#333333")
arrow(RC, 130, RC, 175)

box(RX, 328, RW, 162)
text(RC, 362, "Order book " + sub("B", "t+1", 16), 26, 700)
arrow(RC, 280, RC, 325)
asks = [(376, 70), (394, 120), (412, 170)]
bids = [(434, 150), (452, 110), (470, 60)]
for y, w in asks:
    add(f'<rect x="{RX + 24}" y="{y}" width="{w}" height="12" fill="#9CA3AF"/>')
for y, w in bids:
    add(f'<rect x="{RX + 24}" y="{y}" width="{w}" height="12" fill="{BLUE}"/>')
text(RX + RW - 14, 400, "asks", 17, 400, GRAY, "end")
text(RX + RW - 14, 464, "bids", 17, 400, GRAY, "end")

# ---- feedback: the new message and the new book become the next position
FY = 520
add(f'<polyline points="{RC},{492} {RC},{FY} {NX},{FY} {NX},{B_Y + T_H + 5}" fill="none" stroke="{GRAY}" stroke-width="2" '
    f'stroke-dasharray="7 6" marker-end="url(#hg)"/>')
text(1050, FY - 12, "the new message and the new book become the next position", 21, 400, "#333333")

add('</svg>')
p = Path(__file__).parent / "figures" / "schematic.svg"
p.write_text("\n".join(out))
print("wrote", p)
