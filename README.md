# vLLM - CPU-Only Source Installation

This guide explains how to install **vLLM** from source on a CPU-only machine using [Ubuntu 24.04 WSL](https://apps.microsoft.com/detail/9nz3klhxdjp5?hl=en-US&gl=IL)

---

## Step 1: Update System and Install Build Tools

```bash
sudo apt-get update -y
sudo apt-get upgrade -y
sudo apt-get install -y gcc-12 g++-12 build-essential
sudo update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-12 10 --slave /usr/bin/g++ g++ /usr/bin/g++-12
sudo apt-get install -y cmake python3-dev git
sudo apt install python3.12-venv
sudo apt install -y libnuma-dev numactl build-essential python3-dev ninja-build

```

---

## Step 2: Create a Python Virtual Environment

```bash
python3 -m venv ~/vllm_cpu_env
source ~/vllm_cpu_env/bin/activate
```

---

## Step 3: Upgrade Python Packaging Tools

```bash
pip install --upgrade pip setuptools wheel packaging ninja numpy
```

---

## Step 4: Clone vLLM Repository

```bash
git clone -b v0.10.1.1 https://github.com/vllm-project/vllm.git
cd vllm
git checkout v0.10.1.1
```

---

## Step 5: Install CPU Dependencies

```bash
pip install setuptools_scm
pip install -r requirements/cpu-builc.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r requirements/cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu

```

---

## Step 6: Install vLLM from Source (CPU Only)

```bash
VLLM_TARGET_DEVICE=cpu python setup.py install
```

---

## Step 7: Verify Installation

```bash
python -c "import vllm; print('vLLM installed successfully')"
```

If you see `vLLM installed successfully`, the installation is complete.


# Running TinyStories

# Debugging vLLM Cpu version
