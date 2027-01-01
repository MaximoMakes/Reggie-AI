# Reggie-AI
A local AI that can do some stuff, but mostly speaks in Shakesperean Toronto Mans.

## Reggie on AWS · training preview

[Run the EC2 preview](aws/README.md) to fine-tune the last layers of a private Reggie Midget (91.9M) or Reggie Manz (809.9M) checkpoint on one NVIDIA GPU. The command-line worker supports time limits, resumable checkpoints, direct answers and optional private S3 backups. The repository contains the code. Model weights and training data stay with the owner.

With Python, PyTorch and NumPy installed, try the offline checks from the repository root.

~~~sh
python aws/reggie.py doctor --device cpu
python aws/test_preview.py
~~~

## Reggie Foundry 1.5 for Fedora Asahi

This branch adds the Linux ARM64 port in [foundry-asahi](foundry-asahi/README.md). The original project remains in [reggie](reggie).

~~~sh
git clone --depth 1 --branch foundry-asahi-1.5 https://github.com/MaximoMakes/Reggie-AI.git Reggie-Asahi
cd Reggie-Asahi
sudo dnf install python3.13 gcc-c++
python3 foundry-asahi
~~~

Run the installer as a regular user. It creates a private environment and local desktop launcher. The bundled Readers, training studio, and ReggieTensor commands run on the CPU. See [installation and checks](foundry-asahi/README.md) for the optional native build, available models and data locations.
