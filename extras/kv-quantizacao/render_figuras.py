"""Produz quatro SVGs de leitura independente para artigo/post."""
import json
from pathlib import Path
from html import escape

HERE = Path(__file__).parent
DIR = HERE / "figuras"
DIR.mkdir(exist_ok=True)
BG, WHITE, MUTED, GOLD, TEAL, BLUE, PURPLE = (
    "#0F172A", "#F8FAFC", "#CBD5E1", "#FBBF24", "#5EEAD4", "#93C5FD", "#C4B5FD"
)


class Vector:
    def __init__(self):
        self.parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1400 790" width="1400" height="790">']
        self.rectangle((0,0,1400,790), fill=BG)

    def rounded_rectangle(self, pos, radius=0, fill=WHITE, outline=None, width=1):
        x,y,r,b = pos
        self.parts.append(f'<rect x="{x}" y="{y}" width="{r-x}" height="{b-y}" rx="{radius}" fill="{fill}" stroke="{outline or "none"}" stroke-width="{width}"/>')

    def rectangle(self, pos, fill=WHITE):
        self.rounded_rectangle(pos, fill=fill)

    def line(self, pos, fill=WHITE, width=1):
        x,y,r,b=pos
        self.parts.append(f'<line x1="{x}" y1="{y}" x2="{r}" y2="{b}" stroke="{fill}" stroke-width="{width}"/>')

    def polygon(self, pairs, fill=WHITE):
        pts=' '.join(f'{x},{y}' for x,y in pairs)
        self.parts.append(f'<polygon points="{pts}" fill="{fill}"/>')

    def save(self, path):
        path.write_text("\n".join(self.parts + ["</svg>"]) + "\n", encoding="utf-8")


def pic():
    im = Vector()
    return im, im


def put(draw, x, y, text, size=32, color=WHITE, bold=False):
    weight = 700 if bold else 400
    draw.parts.append(f'<text x="{x}" y="{y+0.95*size}" font-size="{size}" font-family="DejaVu Sans, sans-serif" font-weight="{weight}" fill="{color}">{escape(text)}</text>')


def rect(d, coords, fill="#1E293B", outline=None):
    d.rounded_rectangle(coords, radius=18, fill=fill, outline=outline, width=3)


def arrow(d, x, y, end):
    d.line((x, y, end, y), fill=MUTED, width=5)
    d.polygon([(end, y), (end-14, y-9), (end-14, y+9)], fill=MUTED)


im, d = pic()
put(d, 66, 58, "SÉRIE TRANSFORMERS   /   LABORATÓRIO 07", 27, TEAL, True)
put(d, 62, 124, "Quantização do KV cache", 69, WHITE, True)
put(d, 68, 235, "Os mesmos pesos. Uma memória mais compacta.", 37, MUTED)
rect(d, (70, 337, 575, 617))
rect(d, (825, 337, 1330, 617))
put(d, 113, 380, "PESOS DO MODELO", 32, BLUE, True)
put(d, 113, 458, "FP32 → FP32", 47, WHITE, True)
put(d, 113, 546, "Nada foi retreinado.", 29, MUTED)
arrow(d, 609, 470, 794)
put(d, 864, 380, "MEMÓRIA DA CONVERSA", 31, TEAL, True)
put(d, 864, 458, "FP32 → até 2 bits", 41, WHITE, True)
put(d, 864, 546, "Só K/V antigos mudam.", 29, MUTED)
put(d, 68, 706, "Experimento com o mini Transformer em PyTorch", 28, GOLD)
im.save(DIR / "00-capa.svg")

im, d = pic()
put(d, 62, 58, "1  /  COMO ORGANIZAR OS BLOCOS", 30, TEAL, True)
put(d, 62, 122, "Chaves e valores pedem eixos diferentes", 53, WHITE, True)
for idx, (tx, title, subtitle, color) in enumerate((
    (65,"K · CHAVES","Agrupa posições do mesmo canal.", BLUE),
    (729,"V · VALORES","Agrupa canais do mesmo token.", TEAL))):
    rect(d, (tx, 220, tx+609, 631))
    put(d, tx+34, 247, title, 34, color, True)
    put(d, tx+34, 300, subtitle, 25, MUTED)
    put(d, tx+151, 355, "canais →", 24, MUTED)
    put(d, tx+345, 477, "posições ↓", 24, MUTED)
    for i in range(4):
        for j in range(6):
            sel = (j == 2) if idx == 0 else (i == 2)
            x, y = tx+47+j*47, 400+i*45
            d.rounded_rectangle((x,y,x+39,y+37), radius=5, fill=color if sel else "#475569")
    put(d, tx+34, 584, "Cada grupo guarda mínimo e escala.", 24, MUTED)
put(d, 65, 691, "Passado: códigos empacotados.   |   Cauda recente: FP32.", 31, GOLD, True)
im.save(DIR / "01-eixos.svg")

im, d = pic()
put(d, 62, 58, "2  /  ARMAZENAMENTO REAL DO CACHE", 30, TEAL, True)
put(d, 62, 122, "O byte que desaparece e o byte que fica", 53, WHITE, True)
base = 315
for i, (label, code, metadata, tail, pct) in enumerate((
        ("FP32",32768,0,0,"referência"),
        ("8 bits",7680,7680,2048,"−46,9%"),
        ("4 bits",3840,7680,2048,"−58,6%"),
        ("2 bits",1920,7680,2048,"−64,5%"))):
    y = 255+i*110
    put(d, 65, y+9, label, 33, WHITE, True)
    x = base
    for n, c in zip((code, metadata, tail),(BLUE, PURPLE, GOLD)):
        if n:
            end = x+n/32768*730
            d.rectangle((x,y,end,y+63),fill=c)
            x = end
    put(d, x+18, y+13, f"{(code+metadata+tail)/1024:g} KiB  ·  {pct}", 24, WHITE, True)
for x, label, col in [(65,"K/V (ou códigos)",BLUE),(510,"mínimo + escala",PURPLE),(950,"cauda FP32",GOLD)]:
    d.rectangle((x,717,x+24,741),fill=col)
    put(d,x+35,710,label,26,MUTED)
im.save(DIR / "02-bytes.svg")

result = json.loads((HERE / "resultados.json").read_text())
focus = [r for run in result["runs"] for r in run["rows"] if r["length"] == 128]
im, d = pic()
put(d, 63, 56, "3  /  MINI TRANSFORMER EM PYTORCH", 30, TEAL, True)
put(d, 63, 120, "O fato distante sobreviveu à compressão?", 52, WHITE, True)
put(d, 63, 200, "128 tokens  ·  mesmas entradas e pesos em cada comparação", 29, MUTED)
for i, distance in enumerate((4,64,124)):
    x = 70+i*450
    rect(d,(x,270,x+406,682))
    put(d,x+24,292,f"Distância: {distance}",29,WHITE,True)
    for j,(mode,color) in enumerate(zip(("fp32","8b","4b","2b"),(BLUE,TEAL,PURPLE,GOLD))):
        rs = [r for r in focus if r["mode"] == mode and r["distance"] == distance]
        score = 100*sum(r["hits"] for r in rs)/sum(r["n"] for r in rs)
        y = 373+j*70
        put(d,x+24,y,mode.upper(),24,color,True)
        d.rounded_rectangle((x+107,y+7,x+278,y+31),radius=5,fill="#475569")
        if score:
            d.rounded_rectangle((x+107,y+7,x+107+score/100*171,y+31),radius=5,fill=color)
        put(d,x+290,y,f"{score:.1f}%".replace(".",","),24,WHITE,True)
put(d, 65, 719, f"{len(result['runs'])} sementes  ·  tarefa sintética de recuperar um valor",28,MUTED)
im.save(DIR / "03-acertos.svg")
