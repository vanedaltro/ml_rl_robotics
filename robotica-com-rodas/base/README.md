# Base didática: bípede com rodas em MuJoCo CPU

Modelo independente criado a partir do roteiro da série, sem copiar arquivos de um
robô comercial. As pernas são simplificadas e o contato usa os parâmetros do
MJCF. Nenhum resultado valida hardware real.

- `wheel_biped.xml`: chão, base livre, quadris/joelhos, rodas, atuadores, IMU e encoders.
- `wheel_biped.py`: reset e avanço da física, conversão de ação, 24 observações e PD de referência.
- `lqr_sagital.py`: LQR reduzido a quatro estados, linearizado em torno da pose neutra.
- `wheel_env.py`: contrato Gymnasium registrado como `WheelBiped-v0`; `TimeLimit` externo.

Na pasta `robotica-com-rodas`, use `PYTHONPATH=base` (PowerShell: `$env:PYTHONPATH = "base"`)
antes de importar. Bibliotecas testadas em macOS Apple Silicon, Python 3.13:
MuJoCo 3.3.7, Gymnasium 1.2.2, NumPy 2.5.5.

O array de ação usa esta ordem: quadril E, joelho E, quadril D, joelho D e
rodas E/D. O vetor de observação usa gravidade projetada (3), giro da IMU (3),
posições dos quatro eixos das pernas (4), velocidades das pernas e rodas multiplicadas
por 0,1 (6), comando (2), ação anterior (6). A posição linear da base não entra
na política, embora o modo de referência PD/LQR use o estado privilegiado da simulação.
