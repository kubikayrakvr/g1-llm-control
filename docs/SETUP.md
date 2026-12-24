# Setup

**Generated policies are run as code.** The policy runner limits imports and time per call, but it is not a security boundary. Use a container or a separate account without credentials.

The simulator uses Python 3.11. Each parallel worker needs about 900 MB of GPU memory.

1. Clone this repository anywhere. Paths are found relative to it.
2. Get NVIDIA's GR00T-WholeBodyControl, and follow its own instructions for the model files. To keep it elsewhere, set `GROOT_DIR` to its absolute path.
   ```bash
   git clone https://github.com/NVlabs/GR00T-WholeBodyControl.git src/GR00T-WholeBodyControl
   git -C src/GR00T-WholeBodyControl checkout 1e1ec4f5f27e6c3e03048f693bd7c60cce04afda
   ```
3. Apply the local changes and build the controller. From the root of this repository:
   ```bash
   REPO=$PWD
   cd "${GROOT_DIR:-$REPO/src/GR00T-WholeBodyControl}"
   patch -p1 --dry-run < "$REPO/patches/sonic_local.patch"   # check first
   patch -p1 < "$REPO/patches/sonic_local.patch"
   cd gear_sonic_deploy && source scripts/setup_env.sh && just build
   ```
   The patch keeps ROS headers from shadowing the SDK's, loads the SDK's CycloneDDS, and reads the DDS domain from `SONIC_DDS_DOMAIN` so that several simulator and controller pairs can run side by side.
4. Simulator environment: create `.venv_sim` inside the GR00T repository and install `requirements-sim.txt` in it. Put the path of the GR00T repository in a `.pth` file in its `site-packages` so that `import gear_sonic` works.
5. LLM environment: a separate environment with Python 3.12 or later and `requirements-llm.txt`. Set `GOOGLE_APPLICATION_CREDENTIALS` to a Vertex AI service-account JSON file, kept outside the repository.

## Environment

| | |
|---|---|
| CPU, memory | Intel Core i7-12700H (14 cores, 20 threads), 32 GB |
| GPU | NVIDIA RTX A1000 Laptop, 4 GB; at most 4 parallel workers |
| OS | Ubuntu 24.04.4, ROS 2 Jazzy |
| GPU driver | 595.112.07 |
| Python packages | `requirements-sim.txt`, `requirements-llm.txt` |
| Model | `gemini-4-neon` on Vertex AI, location `global`, thinking level `high`, temperature 1.0 |
| GR00T-WholeBodyControl | `1e1ec4f` with `patches/sonic_local.patch` |
