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
pip install -r requirements/cpu-build.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r requirements/cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu

```

---

## Step 6: Install vLLM from Source (CPU Only)

You can choose one of the following installation methods: 

**Regular install:**
```bash
VLLM_TARGET_DEVICE=cpu python setup.py install
```

**Editable install (for development):**
```bash
VLLM_TARGET_DEVICE=cpu CMAKE_ARGS="-DVLLM_TARGET_DEVICE=cpu" pip install -e . --no-build-isolation
```

---

## Step 7: Verify Installation

```bash
python -c "import vllm; print('vLLM installed successfully')"
```

If you see `vLLM installed successfully`, the installation is complete.


<br>


# Running TinyStories
## Step 1: Download the Model Files

Due to SSL certificate issues, downloaded the model files manually from [Hugging Face](https://huggingface.co/arnir0/Tiny-LLM/tree/main).
<br>
Place the downloaded files inside a folder named *Tiny-LLM*.

---

## Step 2: Organize Your Project
Create a project folder like this:

```bash
run-tiny-llm/
├── Tiny-LLM/        # model files
└── run-model.py     # script to run the model
```

---

## Step 3: Create the Python Script

Inside run-model.py, add:

```python
from vllm import LLM, SamplingParams

def main():
    llm = LLM(model="./Tiny-LLM")

    params = SamplingParams(
        temperature=0.7,
        max_tokens=200
    )

    prompt = "Once upon a time in a magical forest,"

    for output in llm.generate([prompt], sampling_params=params):
        print(output.outputs[0].text)

if __name__ == "__main__":
    main()
```

---

## Step 4: Run the Model

Activate your virtual environment and execute the script:

```bash
cd run-tiny-llm
source ~/vllm_cpu_env/bin/activate
python run-model.py
```

The model will generate text and display it in the console.


<br>

# VS Code Setup (Recommended Extensions)

For better development and debugging experience in VS Code, install the following extensions


| Extension            | ID                                  |
| -------------------- | ----------------------------------- |
| Python               | `ms-python.python`                  |
| C/C++ Extension Pack | `ms-vscode.cpptools-extension-pack` |


<br>


# Debug Build (C++ with GDB)

If you want to debug inside the C++ source code with no compiler optimizations, follow these steps:

## Step 1. Install required tools:
```bash
sudo apt install -y ccache ninja-build
```

---

## Step 2. Generate CMake presets:
```bash
python tools/generate_cmake_presets.py --force-overwrite
```
When prompted about nvcc, press Enter (this is for GPU and can be ignored).

---

## Step 3: Update CMakeUserPresets.json

After running generate_cmake_presets.py, open the generated file vllm/CMakeUserPresets.json.
<br>
Modify the preset as follows:

Changes:

```name:``` change from ```release``` → ```debug```
<br>
```binaryDir:``` change to ```cmake-build-debug```
<br>
```CMAKE_BUILD_TYPE:``` change to ```Debug```

Additions (inside the "configurePresets" section):

```"CMAKE_C_FLAGS": "-O0 -g"```
<br>
```"CMAKE_CXX_FLAGS": "-O0 -g"```
<br>
```"VLLM_TARGET_DEVICE": "cpu"```

---

## Step 4. Configure the build:
```bash
cmake --preset debug
```

---

## Step 5. Build and install (rerun this after every change):
 ```bash
cmake --build --preset debug --target install
```


<br>


# Debugging with GDB :

After building vLLM in Debug mode, simply run your Python script and then attach GDB to the running Python process. 
<br>
From there, you can set breakpoints in the C++ source files and step through execution.
