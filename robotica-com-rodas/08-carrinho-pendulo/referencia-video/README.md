# Resultados fornecidos com o vídeo

Os três arquivos desta pasta são os logs originais, sem alterações. A comparação do vídeo usou ângulos de 0° a 180°, janela de 8 segundos e 256 amostras de MPC por decisão no ensaio principal. Na máquina do vídeo, as medianas reportadas para PID/LQR/MPC/PPO foram 7,6 µs / 4,5 µs / 71,9 ms / 43,5 µs, respectivamente. PID e LQR passaram nos pontos de 0°, 10°, 20° e 30°; MPC e PPO passaram nos 19 pontos dessa grade positiva. Isso não comprova sucesso para ângulos intermediários, negativos ou em hardware real.

Não compare esses valores diretamente aos do Mac. O código atual também testa ângulos negativos, reinicia a semente do MPC a cada cenário, aplica a perturbação física de massa e inércia de forma consistente e mede o estado após cada ação. O perfil amostrado usa 32 sequências em vez de 256.
