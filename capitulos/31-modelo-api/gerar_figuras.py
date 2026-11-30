"""Gera figuras editoriais em PNG com os dados medidos do capítulo."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BASE = Path(__file__).resolve().parent
OUT = BASE / "figuras"
OUT.mkdir(exist_ok=True)
DARK, WHITE, LIGHT, SUB = "#10192a", "#f8fbff", "#f3f6fc", "#475675"
MINT, BLUE, AMBER = "#4ce2ba", "#4358c9", "#eea755"
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 140, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 11})


def canvas(name, title, subtitle, dark=False):
    bg, fg = (DARK, WHITE) if dark else (LIGHT, DARK)
    f = plt.figure(figsize=(12, 6.0), facecolor=bg)
    a = f.add_axes([0, 0, 1, 1], xlim=(0, 12), ylim=(0, 6))
    a.axis("off")
    a.text(.50, 5.56, name, color=MINT if dark else BLUE, weight="bold", fontsize=12)
    a.text(.50, 4.95, title, color=fg, weight="bold", fontsize=29)
    a.text(.52, 4.55, subtitle, color="#b9c8e5" if dark else SUB, fontsize=13)
    return f, a


def card(a, x, y, w, h, heading, desc, dark=False, accent=None):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=.14",
                               fc="#1b2a43" if dark else "#ffffff",
                               ec="#354c6e" if dark else "#dce4f2", lw=1.3))
    a.text(x+.20, y+h-.35, heading, fontsize=15, color=accent or (WHITE if dark else DARK), weight="bold")
    a.text(x+.20, y+h-.69, desc, fontsize=11.5, color="#b9c8e5" if dark else SUB,
           va="top", linespacing=1.45)


def arrow(a, x1, y1, x2, y2, dark=False):
    a.annotate("", (x2, y2), (x1, y1), arrowprops={"arrowstyle": "-|>", "color": MINT if dark else BLUE, "lw": 2})


def save(f, filename):
    f.savefig(OUT / filename, facecolor=f.get_facecolor(), dpi=144)
    plt.close(f)


f, a = canvas("SÉRIE ML & ROBÓTICA   /   CAPÍTULO 31", "Do modelo treinado à API",
              "Dois backends. Um artefato. E um segundo caso: decidir quando o desconto compensa.", True)
card(a, .64, 2.10, 3.15, 1.55, "01  ·  Treino", "Dados sintéticos\nColunas, escala e pesos", True, MINT)
card(a, 4.45, 2.10, 3.10, 1.55, "02  ·  Contrato", "Versões, limiar\ne teste de referência", True, MINT)
card(a, 8.23, 2.10, 3.15, 1.55, "03  ·  Serviço", "FastAPI (Python)\nAxum (Rust)", True, MINT)
arrow(a, 3.90, 2.86, 4.32, 2.86, True)
arrow(a, 7.66, 2.86, 8.10, 2.86, True)
a.text(.65, .91, "ANTIFRAUDE  /  PARIDADE DE INFERÊNCIA  /  CHURN EM TELECOM", color=WHITE,
       weight="bold", fontsize=13)
save(f, "01-capa.png")

f, a = canvas("01   /   ARQUITETURA", "A régua precisa viajar com o modelo",
              "Dois processos, o mesmo contrato; nenhuma API recalcula a escala.")
card(a, .61, 2.08, 2.95, 1.58, "Laboratório", "Treino: scaler + logística\nValidação: escolhe limiar")
card(a, 4.42, 2.08, 3.12, 1.58, "Artefato JSON", "Colunas e ordem, μ, σ\nPesos, viés e limiar")
card(a, 8.45, 2.08, 2.95, 1.58, "APIs", "FastAPI  /  Axum\nScore e decisão")
arrow(a, 3.68, 2.85, 4.29, 2.85)
arrow(a, 7.66, 2.85, 8.32, 2.85)
a.text(.65, 1.36, "Barreira de release: compara as probabilidades e decisões com o lote de teste do notebook.",
       color=BLUE, weight="bold", fontsize=12)
a.text(.65, .83, "Mudou o limiar? Mude a versão da decisão e rode novamente a suíte de paridade.", color=SUB, fontsize=11)
save(f, "02-contrato.png")

http = json.loads((BASE / "resultados-http.json").read_text())
f, a = canvas("02   /   MEDIÇÃO HTTP", "As previsões batem. E a latência?",
              "6.000 chamadas cronometradas por API, sem concorrência, em conexões reaproveitadas.")
b = f.add_axes([.17, .18, .73, .45], facecolor=LIGHT)
metric = ("p50", "p95", "p99")
allv = []
for offset, (api, info) in enumerate(http["apis"].items()):
    vals = [info["latencia_agregada_ms"][m] for m in metric]
    allv.extend(vals)
    bars = b.barh([i + (offset-.5)*.32 for i in range(3)], vals, .30,
                  color=(BLUE, "#008770")[offset], label=api)
    b.bar_label(bars, labels=[f"{v:.3f}".replace(".", ",") for v in vals], padding=5, color=DARK, fontsize=10)
b.set_yticks(range(3), metric)
b.invert_yaxis()
b.set_xlim(0, max(allv)*1.26)
b.set_xlabel("Milissegundos por chamada HTTP")
b.spines["left"].set_visible(False)
b.legend(frameon=False, loc="lower right")
a.text(.63, .28, "Loopback local. Inclui HTTP e leitura da resposta; não é teste de carga nem SLA.", color=SUB, fontsize=10)
save(f, "03-latencia.png")

f, a = canvas("03   /   CHURN EM TELECOM", "Risco de cancelar × efeito do desconto",
              "O score ordena a fila. O experimento mede se a oferta muda o desfecho.")
card(a, .62, 2.16, 3.05, 1.48, "Risco sem oferta", "Quem pode cancelar\nnos próximos 30 dias?")
card(a, 4.47, 2.16, 3.05, 1.48, "Experimento A/B", "Oferta × controle,\npor sorteio")
card(a, 8.32, 2.16, 3.05, 1.48, "Decisão econômica", "Margem incremental\nmenos custo da oferta")
arrow(a, 3.79, 2.89, 4.34, 2.89)
arrow(a, 7.64, 2.89, 8.20, 2.89)
a.text(.62, 1.14, "Se o cliente ia ficar de qualquer jeito, um desconto pode reduzir a margem sem evitar cancelamento.",
       color=BLUE, weight="bold", fontsize=11.2)
save(f, "04-churn-fluxo.png")

churn = json.loads((BASE / "churn/resultados-cpu.json").read_text())
f, a = canvas("04   /   CHURN EM NÚMEROS", "Um desconto pode custar mais do que salva",
              "Valor líquido esperado em 18.000 clientes sintéticos. Base: não oferecer a ninguém.")
b = f.add_axes([.23, .18, .69, .45], facecolor=LIGHT)
names = ["Por risco", "Aleatório, mesma verba", "Para todos", "Sem oferta"]
keys = ["segmentada", "aleatoria_mesma_verba", "todas", "nenhuma"]
vals = [churn["politicas_teste"][key]["economia_liquida"]/1000 for key in keys]
bars = b.barh(names, vals, .56, color=["#008770", "#b54d42", "#b54d42", "#7383a5"])
b.axvline(0, color="#536482", lw=1)
for rect, v in zip(bars, vals):
    b.text(v + (1.4 if v >= 0 else -1.4), rect.get_y()+.28, f"{v:+.1f}".replace(".", ",") if v else "0",
           ha="left" if v >= 0 else "right", va="center", color=DARK, fontsize=11, weight="bold")
b.set_xlim(-96, 44)
b.invert_yaxis()
b.set_xlabel("R$ mil (simulação)")
b.spines["left"].set_visible(False)
a.text(.63, .26, "Premissas: 180 reais de margem por cancelamento evitado; 12 reais de custo médio por oferta.",
       color=SUB, fontsize=10)
save(f, "05-churn-economia.png")
