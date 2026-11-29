# 06 · Da simulação para o real

Que vantagem o controlador ganha ao ver variações durante o ajuste? Aqui você pode medir o efeito sem treinar uma rede e sem acessar um robô. O laboratório usa uma **redução sagital didática do equilíbrio sobre rodas**, independente do MJCF: apenas inclinação e giro. Ele não modela contato, pernas, deslocamento ou dinâmica dos motores. O vídeo apresenta randomização de domínio em um projeto maior; este código é um experimento complementar de **ajuste de ganhos de PD**, não PPO.

```sh
cd robotica-com-rodas/06-sim2real
python3 -m unittest discover -v
python3 robustez.py
```

## O experimento

A dinâmica aproximada é `theta'' = 8 sin(theta) - (tração / massa) * u`. O passo é 20 ms. O comando PD saturado entra em uma fila de atraso; ruído e viés afetam as medições, sem alterar diretamente o estado do simulador. Um impulso em 1 s perturba o giro. Estes parâmetros são sintéticos e não são especificações de hardware.

```text
θ, giro ─→ IMU simulada ─→ PD ─→ saturação ─→ fila de atraso ─→ dinâmica ─┐
 ▲                                                                          │
 └──────────────────────────── θ, giro atualizados ─────────────────────────┘
```

Os dois ajustes percorrem a mesma grade de ganhos, em 12 cenários cada. O primeiro mantém a dinâmica nominal, mas varia estado inicial e impulso; o segundo varia também massa, tração, atraso (até 100 ms), viés e ruído. A seleção minimiza, em ordem, o número de quedas e `RMS + 0,035 × média do comando aplicado ao quadrado`. Na avaliação, os dois candidatos usam os mesmos 32 mundos e sequências de ruído de sementes diferentes das usadas no ajuste. Um cenário de estresse amplia as faixas em 50%. Contamos falha quando a inclinação ultrapassa 0,6 rad, em até cinco segundos de simulação.

| Avaliação | PD ajustado no nominal (33, 8) | PD ajustado com variações (27, 6) |
|---|---:|---:|
| Variado: quedas / 32 | 0 | 0 |
| Variado: inclinação RMS média | 0,0311 rad | 0,0359 rad |
| Variado: média do comando aplicado² | 1,77 | 1,30 |
| Estresse: quedas / 32 | 1 | 2 |

A randomização reduziu esforço no teste variado, porém piorou o erro e não melhorou as quedas sob estresse. Este resultado é específico da faixa, da grade, das sementes e do critério do laboratório. O RMS por episódio inclui os passos até a interrupção, por isso não substitui a contagem de quedas. Veja os dados completos em [resultados.json](resultados.json).

Ao transportar a ideia para PPO, sorteie parâmetros durante a coleta de treino, mantenha sementes e cenários de avaliação separados e registre quedas, erro, esforço e saturação. Sem tolerâncias, medições e validação no equipamento, um teste de simulação não autoriza operar hardware.
