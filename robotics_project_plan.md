# Robotics Project Plan: VLA + Isaac Lab + RL

## 1. Knowledge Plan: The Theoretical Pillars
*   **Robotics Kinematics & Control:**
    *   **Forward/Inverse Kinematics (FK/IK):** Converting 3D coordinates into joint angles (θ1, θ2... θ7).
    *   **Operational Space Control:** Commanding the end-effector directly.
*   **Simulation (NVIDIA Isaac Lab):**
    *   **USD (Universal Scene Description):** The file format for NVIDIA Omniverse.
    *   **GPU-Parallel Simulation:** Running thousands of robots simultaneously for fast RL training.
*   **VLA Architecture (OpenVLA):**
    *   **Vision Backbone:** Vision Transformer (ViT) for RGB image processing.
    *   **Action Quantization:** Treating robot actions as tokens in a language model vocabulary.
*   **Reinforcement Learning (RL):**
    *   **PPO (Proximal Policy Optimization):** Standard algorithm for training stable policies.
    *   **Reward Engineering:** Defining success metrics for autonomous learning.

## 2. Learning Plan: Building the Skillset (4-6 Weeks)
*   **Phase 1: Simulation & Robotics (Weeks 1-2)**
    *   Install NVIDIA Isaac Sim and Isaac Lab.
    *   Load a Franka Panda arm and run basic "reaching" tasks using IK.
*   **Phase 2: VLA Model Fundamentals (Week 3)**
    *   Study OpenVLA's architecture and relative end-effector action space.
    *   Run local inference (Image + Text -> Action Vector).
*   **Phase 3: Integration & Data (Week 4)**
    *   Map OpenVLA outputs to Isaac Lab controllers.
    *   Implement Domain Randomization (colors, lighting, positions).
*   **Phase 4: RL Fine-Tuning (Weeks 5-6)**
    *   Set up a Manager-Based RL environment in Isaac Lab.
    *   Fine-tune OpenVLA using PPO.

## 3. Execution Plan: Building the Project
1.  **Environment Setup:** Linux + High-end NVIDIA GPU (RTX 3090+). Install Isaac Lab and `openvla`.
2.  **Scene Creation:** Franka Panda + table + cube + RGB camera in Isaac Lab.
3.  **Sim-to-Sim SFT:** Generate ~100 IK-based trajectories to fine-tune OpenVLA on the simulation's visual style.
4.  **RL Loop:** Implement the reward structure (+1.0 for touch, +10.0 for lift, small time penalty).
5.  **Evaluation:** Test robustness against random object positions and lighting changes.

---

## Appendix: Local Linux Workstation Shopping List (2026)

### Tier 1: "The Researcher" (Recommended)
*Ideal for learning, Isaac Lab simulations, and OpenVLA LoRA fine-tuning.*

| Component | Recommendation | Estimated Price (USD) |
| :--- | :--- | :--- |
| **GPU** | **NVIDIA RTX 4090 (24GB VRAM)** | $1,700 - $2,000 |
| **CPU** | **Intel Core i9-14900K** or **AMD Ryzen 9 7950X** | $550 - $650 |
| **RAM** | **64GB DDR5 (2 x 32GB)** | $200 - $250 |
| **Storage** | **2TB NVMe Gen4/Gen5 SSD** (e.g., Samsung 990 Pro) | $180 - $220 |
| **Motherboard** | **Z790 (Intel)** or **X670E (AMD)** | $300 - $450 |
| **PSU** | **1200W 80+ Platinum** (e.g., Corsair HX1200) | $250 - $300 |
| **Cooling** | **360mm AIO Liquid Cooler** | $150 - $200 |
| **Case** | **High-Airflow Full Tower** (e.g., Corsair 7000D) | $250 |
| **Total Est.** | | **~$3,600 - $4,300** |

### 🚨 Critical Buying Advice for Robotics
1.  **NVIDIA is Mandatory:** Isaac Sim relies on **RT Cores** and **CUDA**. AMD/Apple GPUs are not supported for the simulation engine.
2.  **VRAM is the Bottleneck:** 24GB (RTX 4090) is the absolute minimum for running OpenVLA and Isaac Lab simultaneously.
3.  **OS Choice:** Install **Ubuntu 22.04 LTS**. Avoid 24.04 for now to ensure driver compatibility with NVIDIA/Omniverse.
4.  **GPU Size:** Modern RTX 4090s are massive (3.5 - 4 slots). Ensure your case and motherboard can accommodate the physical size.

---

## Technical Deep Dive: OpenVLA Inference

### 1. The Roles of AutoProcessor and Model
The inference pipeline is split into two distinct stages:

*   **AutoProcessor (The Sensory Organs):**
    *   **Tokenizer (Text):** Converts natural language instructions (e.g., "Pick up the bottle") into a sequence of numerical tokens. It also handles the specific prompt formatting required by OpenVLA (`In: [instruction]\nOut:`).
    *   **Feature Extractor (Vision):** Resizes the input image to exactly **224x224 pixels**, normalizes the color channels, and prepares a `pixel_values` tensor.
*   **Model (The Brain - OpenVLA-7B):**
    *   **Vision Encoder (SigLIP):** Processes the 224x224 image into visual tokens.
    *   **Multimodal Projector:** A "bridge" layer that aligns visual tokens with text tokens so the LLM can understand both.
    *   **LLM Backbone (Llama-based):** The core 7-billion parameter network that predicts the next "tokens" in the sequence.
    *   **Action Head:** Maps the predicted tokens into a **7-dimensional action vector** representing real-world robot movement.

### 2. Understanding the Output: Relative (Delta) Actions
OpenVLA predicts **Relative Actions** rather than absolute coordinates:
*   **Delta X, Y, Z:** The intended change in position (in meters) from the current pose.
*   **Delta Roll, Pitch, Yaw:** The intended change in wrist orientation (in radians).
*   **Gripper:** A binary-like value where `< 0.5` typically indicates "close" and `> 0.5` indicates "open."

### 3. Quantization on Apple Silicon (MPS)
*   **8-bit vs 4-bit:** While 4-bit quantization is popular, it currently requires **MSLK (Meta Stable Layout Kernels)** which are optimized for NVIDIA GPUs (H100/A100). For Mac Mini (MPS), **8-bit weight-only quantization (`Int8WeightOnlyConfig`)** is used.
*   **Memory Efficiency:** 8-bit quantization reduces the VRAM footprint from **~15GB** to **~7.5GB**, allowing the 7B model to run comfortably within the Unified Memory of a Mac Mini.
*   **Weight-Only:** Only the static weights are quantized to 8-bit; the activations (the data flowing through the model) remain in 16-bit to maintain high precision for control.

### 4. Hybrid Architecture: ViT vs. LLM
OpenVLA is a hybrid model that combines the strengths of Vision Transformers (ViT) and Large Language Models (LLM):

| Layer | Architecture Type | Specific Models | Function |
| :--- | :--- | :--- | :--- |
| **Vision Encoder** | **Vision Transformer (ViT)** | SigLIP + DINOv2 | **"Perception":** Digests the 224x224 image into high-fidelity visual tokens. SigLIP handles semantic meaning, while DINOv2 captures spatial geometry. |
| **Cognition Backbone** | **Autoregressive LLM** | Llama 2 (7B) | **"Reasoning":** Processes visual tokens + text instructions to "predict" the next action tokens in the sequence. |
| **Action Head** | **MLP / Linear Layer** | Custom OpenVLA Head | **"Execution":** Maps the predicted tokens from the LLM into the final **7D action vector** (X, Y, Z, Roll, Pitch, Yaw, Gripper). |

This modular design allows OpenVLA to leverage world-class image recognition and complex reasoning to solve general-purpose robotics tasks.

### 5. Training Data & Coordinate Systems
The performance of a VLA model depends heavily on how the relationship between the camera and the robot is represented in the training data.

#### **A. Trajectory-Based Data**
Training data is organized into **trajectories** consisting of tuples:
`{ Image_at_Time_T, Language_Instruction, Action_Taken_at_Time_T }`
*   **Supervised Learning:** The model is trained to minimize the difference (loss) between its predicted action and the "expert" action recorded in the dataset.

#### **B. Robot-Base Frame (Standard Approach)**
*   **Definition:** Actions are recorded as deltas relative to the **Robot's Base Frame**.
*   **Mechanism:** The model implicitly learns the spatial relationship between pixels and robot movement. It "guesses" where the camera is located based on the visual perspective.
*   **Advantage:** Simple to implement; does not require precise camera extrinsics during inference.
*   **Disadvantage:** Sensitive to camera shifts; moving the camera can break the model's spatial understanding.

#### **C. Camera Frame (Observation-Centric / OC-VLA)**
*   **Definition:** Actions are transformed into the **Camera's Coordinate Frame** during training.
*   **Mechanism:** Uses **Camera Extrinsics** (the rotation/translation between the camera and robot) to re-label the training data.
*   **Advantage:** Superior generalization; the model learns to "move toward what it sees," regardless of where the camera is mounted.
*   **Requirement:** Accurate camera extrinsics are mandatory during the data collection phase to perform the coordinate transformation.

#### **D. Strategic Recommendation**
For the initial stages of this project in **Isaac Lab**, it is recommended to start with the **Robot-Base Frame** approach for simplicity, ensuring a consistent camera position. As the project progresses toward robustness, the **Observation-Centric** approach can be introduced to handle diverse camera viewpoints.

### 6. Two-Loop Control Architecture (Handling Latency)
A major challenge in robotics is the "Latency Gap" between slow, high-level reasoning (VLAs) and fast, low-level motor control (Reflexes). This is resolved using a decoupled architecture:

#### **A. The "Slow" VLA Brain (High-Level Planning)**
*   **Frequency:** ~5–10 Hz (Inference speed on a high-end GPU).
*   **Function:** Processes rich sensory data (images + text) to predict the next strategic movement.
*   **Output:** A single **Delta Action** (relative pose) representing where the robot should be in the next 0.1–0.2 seconds.

#### **B. The "Fast" IK Body (Low-Level Execution)**
*   **Frequency:** 500–1000 Hz (Running in the simulation or on-robot controller).
*   **Function:** Uses **Differential Inverse Kinematics (IK)** to smoothly drive the 7 individual motor joints to reach the VLA's target.
*   **Advantage:** Even if the VLA is "thinking," the robot moves fluidly because the IK controller "fills in the gaps" at a high frequency.

#### **C. Comparison of Control Strategies**
| Strategy | Mechanism | Complexity | Project Choice |
| :--- | :--- | :--- | :--- |
| **Action Chunking** | Model predicts a "chunk" (e.g., 16-50) of future actions at once. | **High:** Requires custom training data and model architecture changes. | *Optional (Future)* |
| **Hierarchical Control** | VLA provides a single target; a fast IK controller handles the execution. | **Low:** Uses the off-the-shelf OpenVLA model and standard robotics controllers. | **Selected (Phase 2)** |

#### **D. Why Hierarchical Control?**
For this project, we will use **Hierarchical Control** (Option B) because it allows us to use the **OpenVLA-7B** model exactly as it is without re-training its "guts." We will leverage the high-performance IK controllers built into **NVIDIA Isaac Lab** to manage the robot's physical stability.

### 7. Training & Data Collection Strategy
To specialize OpenVLA for a specific task (e.g., picking up a cube in simulation), we must provide it with high-quality demonstration data.

#### **A. Data Collection Methods**
| Method | Description | Pros | Cons |
| :--- | :--- | :--- | :--- |
| **Manual Tele-op** | Human controls the robot via keyboard, SpaceMouse, or VR. | Captures "human-like" nuance and recovery from errors. | Slow; subject to human error/fatigue. |
| **Scripted Oracle** | A Python script uses "perfect knowledge" of coordinates to solve the task. | **Fast;** can generate 1,000s of "perfect" trajectories automatically. | Doesn't learn how to handle unexpected physics glitches. |
| **Kinematic Replicas** | Using a 3D-printed "puppet" (GELLO) or master arm (ALOHA) to mirror movements. | Extremely intuitive; best for complex bimanual tasks. | Requires physical hardware and 3D printing. |

#### **B. The "Hybrid" Data Pipeline**
For this project, we will follow a three-step pipeline:
1.  **Record (Scripted Oracle):** Use an IK-based script in **Isaac Lab** to generate ~100 successful trajectories where the cube's initial position is randomized.
2.  **Format (HDF5 to JSON):** Convert the raw simulation data (images, joint states, deltas) into the JSON-formatted trajectories required by the OpenVLA training script.
3.  **Train (LoRA Fine-Tuning):** Use **Low-Rank Adaptation (LoRA)** to update the **Projector** and **Action Head** of the model. This allows us to adapt the 7B model using a single consumer GPU (RTX 4090).

#### **C. Reward Engineering (Reinforcement Learning)**
After initial Supervised Fine-Tuning (SFT), we use RL to "sharpen" the policy:
*   **Touch Reward:** +1.0 when the gripper contacts the target.
*   **Lift Reward:** +10.0 when the object reaches a target height.
*   **Time Penalty:** -0.01 per step to encourage the robot to find the most efficient path.


