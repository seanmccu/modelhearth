"""The local AI stack: a local model on an NVIDIA GPU, and LiteLLM as the gateway to local and cloud models, in
Docker, shared on a tailnet.

The modelhearth command (cli.py) is the public interface. The package exports nothing: its modules, the ones whose
names start with _, are internal and may change in any release.
"""
