# Robotics VLA Project: Mac Mini Setup

This folder contains the optimized setup for running **OpenVLA-7B** inference on a Mac Mini (Apple Silicon).

## Prerequisites
*   **macOS:** Ventura or Sonoma.
*   **Python:** 3.11 (CRITICAL: 3.14+ is currently NOT supported by core AI libraries like `tokenizers`).
*   **RAM:** 16GB+ recommended.

## Installation
Run the following commands in your terminal:

```bash
# 1. Create a virtual environment with Python 3.11
python3.11 -m venv venv
source venv/bin/activate

# 2. Upgrade pip
pip install --upgrade pip

# 3. Install dependencies (CRITICAL: Specific versions for OpenVLA stability)
pip install torch torchvision torchaudio
pip install transformers==4.40.1 tokenizers==0.19.1 timm==0.9.10
pip install accelerate pillow requests

# 4. Install torchao for 8-bit quantization on Apple Silicon
pip install torchao
```

## Running the Test
The script `test_openvla_mac.py` is pre-configured to:
1.  Load **OpenVLA-7B**.
2.  Apply **8-bit weight-only quantization** (Int8WeightOnlyConfig v2) for memory efficiency on Mac.
3.  Execute inference on the **Apple GPU (MPS)**.
4.  Download a sample image and process a text instruction ("Pick up the object").

```bash
source venv/bin/activate
python test_openvla_mac.py
```

## Troubleshooting
*   **ImportError (AutoModelForVision2Seq):** Ensure you are using `transformers==4.40.1`.
*   **PyO3 / Tokenizers error:** This means you are using a Python version newer than 3.12. Recreate your venv with `python3.11`.
*   **Killed: 9:** The Mac ran out of RAM. Ensure you have at least 16GB of Unified Memory.

## Next Steps
1.  **Phase 1:** Test different text instructions in `test_openvla_mac.py`.
2.  **Phase 2:** Prepare for **NVIDIA Isaac Lab** by setting up a Linux machine (Ubuntu 22.04).
3.  **Phase 3:** Integrate VLA with Reinforcement Learning (RL) for closed-loop control in simulation.
