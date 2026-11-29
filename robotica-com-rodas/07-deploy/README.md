# 07 · Do ator ao laço de controle: teste sim-to-sim

A transição para a bancada envolve mais que exportar uma rede: o formato dos sensores, a normalização, o mapeamento da ação e a política de falhas precisam ser compatíveis. Aqui há dois testes, **nenhum deles com hardware**. Não há integração com motores, firmware, ONNX nem política PPO neste laboratório.

```sh
cd robotica-com-rodas/07-deploy
python3 -m unittest discover -v
python3 replay.py
# Com a dependência do modelo base (MuJoCo CPU), faça também:
python3 -m pip install "mujoco==3.3.7"
python3 sim_to_sim.py
```

```text
Sensores simulados → observação (24) → ator → supervisor → ação (6) → MuJoCo
                         ↑             rejeita leituras e ações inválidas
                     última ação
```

No contrato didático, as 24 entradas são gravidade projetada (3), giroscópio (3), ângulos das pernas (4), velocidades das juntas multiplicadas por 0,1 (6), comando (2) e última ação (6). O supervisor monitora leituras inviáveis, inclinação acima de 0,6 rad, saídas inválidas e três atrasos consecutivos. Ele satura ações em ±1, limita a variação a 0,5 por decisão e aplica rampa de dois segundos apenas às pernas. Se há falha, o replay registra o motivo e mantém o estado travado.

O teste de **replay** usa um ator fixo e injeta falhas em sequência conhecida. Em **sim_to_sim.py**, um PD de referência explícito usa estado privilegiado da simulação; ele comprova o encadeamento do contrato, não que a política funcione com sensores reais. Foram aplicadas 25 decisões de 20 ms (0,50 s simulados) antes de uma leitura sintética de 0,70 rad travar o laço. Não há busca de tempo real, e os tempos locais são somente do PD e do supervisor, sem física, espera, comunicação ou atuadores.

Para uma implantação futura, a exportação do ator deve ser validada numericamente na mesma bateria de observações antes do ensaio; inclua normalização, ordem, escalas e saturação. Meça atrasos e jitter de ponta a ponta, trate validade temporal e falhas de comunicação, e valide qualquer estratégia de parada com proteções independentes e equipe qualificada. A saída nula deste replay é um marcador de teste, **não** um procedimento de parada seguro para um robô físico.
