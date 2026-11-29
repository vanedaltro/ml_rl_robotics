"""Executa os testes de cada capítulo em um processo separado."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
LABS = (
    "01-mjcf", "02-equilibrio", "03-gymnasium", "04-mjwarp", "05-ppo",
    "06-sim2real", "07-deploy", "extras", "08-carrinho-pendulo",
)


def main():
    failed = []
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "base"), env.get("PYTHONPATH"))))
    for name in LABS:
        path = ROOT / name
        print(f"\n=== {name} ===", flush=True)
        if not list(path.glob("test_*.py")):
            failed.append(name)
            print("Sem testes encontrados.", flush=True)
            continue
        result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-v"], cwd=path, env=env)
        if result.returncode:
            failed.append(name)
    if failed:
        print("Falhas: " + ", ".join(failed))
        return 1
    print(f"Validação completa: {len(LABS)} pastas.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
