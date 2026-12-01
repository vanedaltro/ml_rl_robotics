# NVIDIA Warp: 2.048 mundos massa-mola no mesmo kernel

![O caminho de um kernel: Python, CPU e CUDA](figuras/fluxo.png)

O laboratório começa com AXPY (`z = a*x + y`) e integra, depois, um
lote de osciladores amortecidos independentes. Roda em CPU por padrão,
sem GPU, dados externos, MuJoCo ou hardware de robótica.

## Rodar

Use Python 3.12 ou mais recente em uma versão com wheels para as dependências fixadas. No Mac Apple Silicon, use Python nativo `arm64` e macOS 14 ou posterior para o wheel de NumPy fixado. A reprodução abaixo foi testada com Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python laboratorio.py --device cpu --saida resultados-locais.json --benchmark 7
python -m unittest -v test_laboratorio.py
```

Para CUDA, rode separadamente em uma máquina com GPU e driver NVIDIA
compatíveis com o pacote Warp instalado:

```bash
python laboratorio.py --device cuda:0 --verificar-cuda --saida resultados-cuda.json
python laboratorio.py --device cuda:0 --benchmark 7 --saida tempos-cuda.json
```

`--verificar-cuda` compara CPU e CUDA no mesmo estado inicial. Uma
solicitação explícita de CUDA sem dispositivo disponível termina com
erro, não troca para CPU silenciosamente. Os testes pulam a verificação
CUDA quando o dispositivo não existe. O primeiro launch pode compilar;
`WARP_CACHE_PATH` permite escolher a pasta de cache. O programa pode
avisar em stderr que não encontrou driver NVIDIA numa máquina só CPU.

## Dinâmica e kernel

A posição de cada mundo é `x` (m) e a velocidade é `v` (m/s).
A força elástica e o amortecimento obedecem a `m*x'' + c*x' + k*x = 0`.
A massa está em kg, a rigidez em N/m e o amortecimento em kg/s. Com
Euler semi-implícito, atualizamos primeiro a velocidade:

```text
a[i]      = (-k[i] * x[i] - c[i] * v[i]) / m[i]
v_nova[i] = v[i] + dt * a[i]
x_nova[i] = x[i] + dt * v_nova[i]
```

`@wp.kernel` marca código compilável; `wp.launch(..., dim=n)` cria
n índices lógicos; `i = wp.tid()` dá o índice do mundo. Os buffers de
`x, v, m, k, c` são separados, com um valor por mundo. Cada invocação
lê e escreve só sua posição no lote, sem troca de dados nem colisões.
O paralelo está no **lote de mundos**; o estado de um passo ainda
depende do anterior. No backend CPU, launches são síncronos e o
exemplo não pressupõe um thread físico para cada índice. Os kernels
CUDA podem retornar ao Python antes de terminar.

A seed 42 gera `x₀∈[-1,1]`, `v₀∈[-0,5; 0,5]`, `m∈[0,8; 1,5]`,
`k∈[2; 6]`, `c∈[0,15; 0,65]` (todos os mundos são subamortecidos).
O JSON inclui a trajetória do mundo 0, amostrada a cada 10 passos,
e os erros máximos no fim, sobre todos os mundos. Há duas referências:

- **NumPy FP64 discreto:** o mesmo integrador e o mesmo estado inicial.
  Erro aqui mede diferença numérica entre implementações.
- **Solução fechada em FP64:** para o mesmo estado inicial,
  `x=e^(-γt)(A cos(ωt)+B sin(ωt))`, com `γ=c/(2m)`,
  `ω=√(k/m−γ²)`, `A=x₀`, `B=(v₀+γx₀)/ω`; a velocidade é
  a derivada analítica. Este erro inclui a discretização do integrador.

## Rodada verificada: CPU Linux

Python 3.12.14, Warp 1.20.0, NumPy 2.5.5, x86-64, AMD EPYC 9V74.
2.048 mundos × 400 passos de 5 ms = 819.200 atualizações de mundo
(a trajetória simulada de cada mundo tem 2 segundos).

| Verificação | Erro máximo em posição | Erro máximo em velocidade |
|---|---:|---:|
| Warp FP32 × NumPy discreto FP64, 5 ms | 8,818e−7 m | 1,419e−6 m/s |
| Warp × solução contínua, 5 ms | 5,851e−3 m | 3,363e−3 m/s |
| Warp × solução contínua, 2,5 ms | 2,921e−3 m | 1,678e−3 m/s |
| Warp × solução contínua, 1,25 ms | 1,459e−3 m | 8,377e−4 m/s |

Ao reduzir o passo pela metade (mesmo horizonte), o erro de
discretização caiu aproximadamente pela metade. Isso é coerente com
a ordem global 1 do método para este problema, não uma garantia
universal para qualquer passo, dinâmica, ou modelo de contato.

O benchmark é opcional, faz aquecimento e sincroniza o dispositivo
antes e depois de cada medição. A mediana inclui o loop Python,
os lançamentos e a execução; exclui JIT, alocações e transferências.
Não cronometra a coleta da trajetória. O valor é específico ao host,
à configuração e à versão; **não é um speedup GPU**, uma medição de
MuJoCo Warp, nem um teste da pilha completa de RL. Nenhuma GPU foi
validada neste ambiente: **5 testes passaram em CPU, 1 foi pulado**.

## Rodada verificada: CPU Apple Silicon

Python 3.12.12 arm64, Warp 1.20.0 e NumPy 2.5.5 em ambiente virtual novo no macOS. Os cinco testes de CPU passaram e o teste CUDA foi pulado. O comando completo com 2.048 mundos reproduziu os erros da tabela acima com os mesmos parâmetros. Consulte [os resultados do Mac](resultados-mac.json).

Referências oficiais: [Basics](https://nvidia.github.io/warp/stable/user_guide/basics.html),
[Runtime](https://nvidia.github.io/warp/stable/user_guide/runtime.html) e
[FAQ](https://nvidia.github.io/warp/stable/user_guide/faq.html).

## Ilustrações

![Mundos independentes simulados em lote](figuras/mundos.png)

![Trajetória e erro final medidos na CPU](figuras/resultados.png)
