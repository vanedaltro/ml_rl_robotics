# Ep. 2 | Equilíbrio: sensores, PD e LQR

Se a base inclina para a frente, a roda precisa reposicionar o contato sob o centro
de massa. A direção dessa ação depende da convenção de eixos: um sinal invertido
faz o controlador acelerar a queda. O laboratório testa o sinal do pitch nos dois
sentidos antes de comparar controladores.

```mermaid
flowchart LR
    S["IMU / estado da simulação"] --> C["PD ou LQR"]
    C --> U["Comando normalizado e saturação"]
    U --> D["Fila de atraso opcional"]
    D --> R["Velocidade alvo nas duas rodas"]
    R --> P["MuJoCo: 10 subpassos"]
    P --> S
```

O quaternion da IMU dá a orientação da base. Transformar o vetor vertical do mundo
para a base produz a gravidade projetada `g = R.T @ [0, 0, -1]`. No plano sagital,
`atan2(g[0], -g[2])` dá o pitch nesta convenção. Chamamos `mj_forward` no final
do passo para que os sensores usados no teste correspondam ao estado observado.

O PD dá uma correção proporcional à inclinação e à taxa de inclinação, mais
realimentação de posição e velocidade. O LQR aproxima o efeito da ação por um
modelo discreto e escolhe um comando considerando erro e esforço:

```text
s = [posição da base, pitch, velocidade linear, taxa de pitch]
s[k + 1] ≈ A @ s[k] + B @ u[k]
J = ∑ (s.T @ Q @ s + u.T @ R @ u)
u = -K @ s
```

A [implementação](../base/lqr_sagital.py) perturba cada componente nos dois
sentidos, simula 20 ms perto da pose neutra e estima o Jacobiano por diferenças
centrais. As outras coordenadas partem fixas. A iteração de Riccati em NumPy
resolve o modelo reduzido de 4 estados e 1 comando, replicado nas duas rodas.
Não é a linearização integral de todos os graus de liberdade nem um certificado
de estabilidade global. Saturação e atrasos ficam fora desse modelo linear.

## Rodar

Na raiz `robotica-com-rodas`:

```bash
PYTHONPATH=base python 02-equilibrio/demo.py
PYTHONPATH=base python 02-equilibrio/demo.py --delay-steps 3
PYTHONPATH=base python -m unittest discover -v -s 02-equilibrio
```

No Mac em CPU, para largada em 0,06 rad, ambos ficaram em pé por 5 s. Sem atraso,
o PD terminou a 0,000516 rad e o LQR a 0,011918 rad. Com atraso de 3 decisões
(60 ms), ambos ainda ficaram em pé, mas o pico de inclinação foi 0,140062 rad
no PD contra 0,064346 rad no LQR. Os resultados são deste modelo e dos ganhos
escolhidos, não uma regra sobre robustez de PD ou LQR. O raio espectral 0,98058
refere-se à matriz linear reduzida **sem atraso**. Quatro testes passaram.

**Exercício:** varie `--pitch` e `--delay-steps` um de cada vez. Compare o pico,
o erro final e o esforço normalizado, sem confundir este último com consumo elétrico.
