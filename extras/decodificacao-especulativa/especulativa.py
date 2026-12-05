"""Decodificação especulativa greedy no mini Transformer do episódio KV cache."""
import argparse
import json
import math
import platform
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kv-cache"))
from kv_cache import TinyCausalLM  # noqa: E402


class PromptLookup:
    """Índice congelado do prompt; só copia tokens já observados no prompt."""
    def __init__(self, prompt, width, order=1):
        if width < 1 or order < 1:
            raise ValueError("Largura e ordem devem ser positivas")
        self.order = order
        self.table = {}
        for j in range(order, len(prompt)):
            key = tuple(prompt[j-order:j])
            candidate = list(prompt[j:j+width])
            if len(candidate) >= len(self.table.get(key, ())):
                self.table[key] = candidate

    def __call__(self, tokens, limit):
        return self.table.get(tuple(tokens[-self.order:]), [])[:limit]


@dataclass
class Counts:
    target_calls: int = 0  # decode apenas; não inclui prefill
    target_input_tokens: int = 0
    drafted: int = 0
    accepted: int = 0
    rejects: int = 0
    no_match: int = 0
    bonus: int = 0


@torch.inference_mode()
def decode(model, prompt, new_tokens, width=0, order=1, trace=False):
    """Mesma regra greedy em ambos os caminhos; width=0 é a referência."""
    if not prompt or min(new_tokens, width) < 0:
        raise ValueError("Prompt vazio, contagem negativa ou largura negativa")
    counts = Counts()
    profile = dict(prefill_ns=0, decode_ns=0, lookup_ns=0,
                   verify_ns=0, commit_ns=0, prefill_and_decode_ns=0)
    if new_tokens == 0:
        return [], counts, profile
    dev = model.tok.weight.device

    def tensor(ids):
        return torch.tensor([ids], dtype=torch.long, device=dev)

    start = time.perf_counter_ns()
    cache = model.attn.make_cache(1, len(prompt)+new_tokens)
    nxt = model(tensor(prompt), cache)[0, -1]
    after_prefill = time.perf_counter_ns()
    history = list(prompt)
    n_total = len(prompt)+new_tokens
    def append(ids):
        counts.target_calls += 1
        counts.target_input_tokens += len(ids)
        return model(tensor(ids), cache)[0]

    def push(t):
        history.append(t)
        if len(history) < n_total:
            return append([t])[-1]
        return None

    if not width:
        while len(history) < n_total:
            nxt = push(int(nxt.argmax()))
    else:
        t0 = time.perf_counter_ns() if trace else 0
        draft = PromptLookup(prompt, width, order)
        if trace:
            profile["lookup_ns"] += time.perf_counter_ns()-t0
        while len(history) < n_total:
            t0 = time.perf_counter_ns() if trace else 0
            # Reserva um token para correção/bônus quando há espaço.
            candidate = draft(history, min(width, n_total-len(history)-1))
            if trace:
                profile["lookup_ns"] += time.perf_counter_ns()-t0
            if not candidate:
                if n_total-len(history) > 1:
                    counts.no_match += 1
                nxt = push(int(nxt.argmax()))
                continue
            t0 = time.perf_counter_ns() if trace else 0
            start_cache = cache.used
            # Uma chamada causal calcula o bloco. O logit anterior ao bloco
            # julga seu primeiro token; cada logit seguinte julga o próximo.
            block = append(candidate)
            expected = torch.cat((nxt.unsqueeze(0), block), dim=0).argmax(-1).tolist()
            if trace:
                profile["verify_ns"] += time.perf_counter_ns()-t0
            t0 = time.perf_counter_ns() if trace else 0
            m = 0
            for got, ref in zip(candidate, expected):
                if got != ref:
                    break
                m += 1
            counts.drafted += len(candidate)
            counts.accepted += m
            history.extend(candidate[:m])
            if m < len(candidate):
                counts.rejects += 1
                # Os valores posteriores continuam no buffer, invisíveis.
                # append() sobrescreve a posição em que a correção entra.
                cache.used = start_cache + m
            else:
                counts.bonus += 1
            nxt = push(expected[m])
            if trace:
                profile["commit_ns"] += time.perf_counter_ns()-t0
    end = time.perf_counter_ns()
    profile.update(prefill_ns=after_prefill-start, decode_ns=end-after_prefill,
                   prefill_and_decode_ns=end-start)
    return history[len(prompt):], counts, profile


def residual_example(draws=100_000, seed=42):
    p, q = (.60, .30, .10), (.20, .50, .30)
    accepted = [min(x, y) for x,y in zip(p,q)]
    r = 1-sum(accepted)
    d = [max(0., x-y)/r for x,y in zip(p,q)]
    rng = random.Random(seed)
    exact, naive = [0]*3, [0]*3
    def pick(probs):
        t = rng.random()
        for i, x in enumerate(probs):
            t -= x
            if t < 0:
                return i
        return len(probs)-1
    for _ in range(draws):
        j = pick(q)
        if rng.random() < min(1., p[j]/q[j]):
            exact[j] += 1
            naive[j] += 1
        else:
            exact[pick(d)] += 1
            naive[pick(p)] += 1
    return dict(target=p, draft=q, accepted_mass=accepted, reject=r,
                residual=d, exact=[a+r*x for a,x in zip(accepted,d)],
                naive=[a+r*x for a,x in zip(accepted,p)], draws=draws,
                seed=seed, exact_mc=[x/draws for x in exact],
                naive_mc=[x/draws for x in naive])


def fit(seed=7, steps=320):
    """Aprende o sucessor +1 mod 32 em contextos sintéticos aleatórios."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed+100)
    m = TinyCausalLM("mha", max_length=128, vocab_size=32)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    for _ in range(steps):
        x = torch.randint(32, (24, 128), generator=g)
        loss = F.cross_entropy(m(x).flatten(0,1), ((x+1)%32).flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return m.eval(), float(loss.detach())


def run(repeats=24, steps=320, new_tokens=48, seed=7):
    if new_tokens < 2 or new_tokens > 64 or repeats < 1 or steps < 1:
        raise ValueError("Use 2–64 tokens, repetições e passos de treino positivos")
    torch.set_num_threads(1)
    m, loss = fit(seed, steps)
    cases = {
        "repetido": [[(s+i)%32 for i in range(64)] for s in (0,7,15,26)],
        "sem_par": [[(s-i)%32 for i in range(16)] for s in (0,7,15,26)],
        "rascunho_errado": [[(s-i)%32 for i in range(64)] for s in (0,7,15,26)],
    }
    rows = []
    for name,prompts in cases.items():
        order = 2 if name == "sem_par" else 1
        modes = [(w,order) for w in (0,1,2,4,8)]
        reference = [decode(m,p,new_tokens)[0] for p in prompts]
        matches = sum(
            x == (p[-1]+j+1)%32
            for p,ids in zip(prompts,reference) for j,x in enumerate(ids))
        # Ordem rodada a cada repetição, mesmos quatro prompts por modo.
        data = {w: [] for w,_ in modes}
        stats = {w: [] for w,_ in modes}
        traces = {w: [] for w,_ in modes}
        for j in range(3):
            for w,o in modes:
                decode(m,prompts[j],new_tokens,w,o)
        for j in range(repeats):
            for w,o in modes[j%len(modes):]+modes[:j%len(modes)]:
                i = j%len(prompts)
                ids,c,t = decode(m,prompts[i],new_tokens,w,o)
                if ids != reference[i]:
                    raise AssertionError(f"Tokens diferem em {name}, width={w}, prompt={i}")
                data[w].append(t)
        for w,o in modes:
            for i,p in enumerate(prompts):
                ids,c,t = decode(m,p,new_tokens,w,o,trace=True)
                assert ids == reference[i]
                stats[w].append(asdict(c))
                traces[w].append(t)
            d = {k:sum(s[k] for s in stats[w]) for k in stats[w][0]}
            decode_times = sorted(t["decode_ns"]/1e6 for t in data[w])
            rows.append(dict(case=name,width=w,order=o,prompt_tokens=len(prompts[0]),
                             oracle_matches=matches,oracle_total=len(prompts)*new_tokens,
                             exact_prompts=len(prompts),new_tokens=new_tokens,
                             acceptance=d["accepted"]/d["drafted"] if d["drafted"] else None,
                             **d, p50_decode_ms=statistics.median(decode_times),
                             p95_decode_ms=decode_times[math.ceil(.95*len(decode_times))-1],
                             p50_e2e_ms=statistics.median(t["prefill_and_decode_ns"]/1e6 for t in data[w]),
                             **{k.replace("_ns","_ms_profiled"):statistics.median(z[k]/1e6 for z in traces[w])
                                for k in ("lookup_ns","verify_ns","commit_ns")}))
    return dict(seed=seed, steps=steps, loss=loss, repeats=repeats,
                torch=torch.__version__,platform=platform.platform(),threads=1,
                params=sum(p.numel() for p in m.parameters()),rows=rows,
                stochastic=residual_example())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--repeats", type=int, default=24)
    p.add_argument("--new-tokens", type=int, default=48)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--output", type=Path, default=Path("resultados.json"))
    a = p.parse_args()
    result = run(a.repeats,a.steps,a.new_tokens,a.seed)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    for row in result["rows"]:
        print(f'{row["case"]:17} k={row["width"]} '
              f'{row["accepted"]}/{row["drafted"]} aceitos '
              f'{row["target_calls"]} chamadas '
              f'p50={row["p50_decode_ms"]:.3f} ms')


if __name__ == "__main__":
    main()
