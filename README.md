# Reggie-AI
A local AI that can do some stuff, but mostly speaks in Shakesperean Toronto Mans.

## Reggie Foundry 1.5 for Fedora Asahi

This branch adds the Linux ARM64 port in [foundry-asahi](foundry-asahi/README.md). The original project remains in [reggie](reggie).

~~~sh
git clone --depth 1 --branch foundry-asahi-1.5 https://github.com/MaximoMakes/Reggie-AI.git Reggie-Asahi
cd Reggie-Asahi
sudo dnf install python3.13 gcc-c++
python3 foundry-asahi
~~~

Run the installer as a regular user. It creates a private environment and local desktop launcher. The bundled Readers, training studio, and ReggieTensor commands run on the CPU. See [installation and checks](foundry-asahi/README.md) for the optional native build, available models and data locations.
