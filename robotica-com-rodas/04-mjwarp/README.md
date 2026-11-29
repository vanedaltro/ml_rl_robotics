# Ep. 4 · Um modelo, muitos mundos com MuJoCo Warp

![Um modelo de física, quatro estados independentes e lote de decisões](lote.svg)

A política precisa de experiências. Em vez de pedir uma experiência por vez ao simulador, podemos juntar estados de robôs independentes num lote e avançá-los na mesma chamada. **4096 mundos** é o tamanho de lote discutido no vídeo, não um resultado de desempenho medido aqui.

## Primeiro valide o significado de um mundo

```sh
python -m pip install mujoco==3.3.7 numpy==2.5.5
cd 04-mjwarp
python -m unittest -v
python bench.py --worlds 4 --steps 2000
python bench.py --xml ../base/wheel_biped.xml --worlds 4 --steps 2000
```

No MuJoCo nativo, `MjModel` é o modelo que todos compartilham; cada mundo tem seu próprio `MjData` e seu próprio controle. Os testes mostram que dois mundos iguais respondem de forma igual, controles opostos não misturam estados e reiniciar um mundo não reinicia os outros. Esse laço **serial** com vários mundos serve de referência de correção, não de benchmark de CPU paralelo.

| Verificação no Mac Apple Silicon | Mundo × subpassos | Observação |
|---|---:|---|
| Carrinho sem contato, em CPU | 4 × 2000 | 8000 passos de física; execução local, toy |
| Bípede didático, em CPU | 4 × 2000 | 8000 passos de física; execução local com o MJCF da série |
| MJWarp em CUDA | até 4096, conforme memória | roteiro fornecido, não executado neste Mac |

## Depois teste a versão CUDA

Use um ambiente Python separado numa máquina com GPU NVIDIA e driver CUDA compatível. Instale as [dependências oficiais do MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp#installation); consulte a [documentação da versão instalada](https://mujoco.readthedocs.io/en/stable/mjwarp/index.html).

```sh
python -m pip install mujoco-warp
python bench.py --backend cuda --worlds 4 --steps 500
python bench.py --backend cuda --worlds 256 --steps 500
python bench.py --backend cuda --worlds 4096 --steps 500
```

O programa começa pela bancada MJCF sem contatos para isolar integração e organização do lote. Executa a mesma condição inicial e o mesmo controle nos dois motores, mede erro em posição/velocidade em cada passo e **para** em caso de divergência. Só depois mede a vazão, com sincronização CUDA antes e depois. A janela medida não inclui inicialização nem cópias da validação, mas inclui o despacho Python por passo. O benchmark é eager, não usa CUDA Graphs.

Para o bípede, repita em lote pequeno com `--xml ../base/wheel_biped.xml`. Diferenças de solver, precisão e contatos podem divergir ou passar apenas com uma tolerância documentada e justificada. Não aumente a tolerância para esconder erro de modelagem. Compare quadros, métricas e observações do ambiente, além de posições e velocidades.

- `nworld` é o eixo de lote. O número de amostras de decisão por rollout também depende de quantas decisões cada mundo toma.
- No bípede, 10 passos de física por ação significam que passos de física/s e decisões/s não são intercambiáveis.
- Para cenas com contato, dimensione `nconmax` e `njmax` de acordo com o modelo e verifique o estado de overflow; o código usa os valores padrão do backend, aceita `--nconmax` e `--njmax` e testa o indicador quando presente (cada passo de validação e fim da medição).
- `wp.to_torch` pode dar uma visão dos mesmos buffers sem copiar para CPU; estabeleça a ordem de execução e controle o tempo de vida da memória compartilhada. `.numpy()` lê no host e é usada apenas na validação, não na área medida.
- Em produção, valide também observação, recompensa e reset parcial contra o ambiente Gymnasium. Esta bancada verifica a física, não substitui o ambiente treinável do episódio anterior.
