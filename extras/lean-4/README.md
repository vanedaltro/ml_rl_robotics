# Extra: Lean 4 e provas verificáveis

Laboratório da trilha de Machine Learning e Robótica. Não é um curso de IA: o objetivo é entender por que **propor** uma prova e **verificar** uma prova são trabalhos separados.

## Rodar

1. Instale Lean 4 com Elan pelo [guia oficial](https://lean-lang.org/learn/). Para ver metas e hipóteses, use o VS Code com a extensão Lean 4.
2. Entre nesta pasta. O arquivo `lean-toolchain` fixa a versão 4.19.0. O Elan baixa essa versão se necessário. Não é preciso instalar Mathlib nem Lake para os exemplos.
3. Execute:

```bash
lean LeanExtra.lean
bash test.sh
```

O script trata avisos como erros, verifica o relatório de axiomas das cinco provas e confirma que uma falsa igualdade é recusada. Para usar um binário oficial extraído manualmente: `LEAN_BIN=/caminho/bin/lean bash test.sh`.

## O que olhar no código

| Teorema | Ideia |
|---|---|
| `modusPonens` | Se temos `P` e uma função de provas `P → Q`, podemos obter uma prova de `Q`. |
| `andSwap` | `intro` introduz a hipótese; `constructor` abre duas metas; `exact` fecha cada uma. |
| `addZero` | A prova de `0 + n = n` tem um caso-base e um passo indutivo. |
| `concreteAdd` | `decide` verifica computacionalmente essa igualdade fechada. |
| `doubleEven` | Para `∃ k, n + n = k + k`, fornecemos o testemunho `n` e usamos reflexividade. |

Mude `12` para `13` em uma **cópia** de `LeanExtra.lean` e observe a mensagem de erro. Depois experimente provar `P ∧ Q → P` com `intro` e `exact`.

## Limites da checagem

O relatório `#print axioms` é sobre as dependências lógicas do teorema. Não confirma que o enunciado traduz a conjectura original, nem substitui a confiança no verificador e no ambiente. Num trabalho real, revise o enunciado formal, valide a versão e as dependências, refaça a checagem em ambiente isolado e use uma verificação independente quando o resultado justificar.

## Diagramas

![Pessoas e táticas constroem o termo de prova; o kernel confere.](imagens/01-da-pergunta-a-prova.svg)

![Lista de auditoria: enunciado, axiomas e verificação.](imagens/02-tres-perguntas.svg)
