# Torch Ops Demo

This project demonstrates a simple custom PyTorch operation implemented in C++.

## Project Structure

```
torch_ops_demo/
│
├── my_ops/
│   ├── my_ops.h
│   ├── my_ops.cpp
│   └── torch_bindings.cpp
├── CMakeLists.txt
└── test.py
```

## Setup Instructions

### 1. Create and Activate Virtual Environment

```bash
cd torch_ops_demo
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Required Python Packages

**PyTorch CPU-only:**

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy
```

## Building the Project

### 3. Build the C++ Extension

1. Create a build folder:
   ```bash
   mkdir build && cd build
   ```

2. Run CMake and make:
   ```bash
   cmake ..
   make -j
   ```

This will create `libmy_ops.so` in the build folder.

## Running the Demo

### 4. Run the Python Demo

```bash
cd ..
python test.py
```

**Expected output:**
```
Python PID is <pid>
add_one: tensor([2., 3., 4.])
mul_two: tensor([2., 4., 6.])
sub_three: tensor([-2., -1., 0.])
```

## Debugging

### Python Debug

1. Open `test.py` in VS Code
2. Select Python interpreter from `venv`
3. Press `F5` or choose "Python: Current File" in `launch.json`
4. Set breakpoints and inspect variables

### C++ Debug

1. Run `test.py` normally
2. In VS Code, choose "(gdb) Attach" from `launch.json`
3. Select the Python process
4. Set breakpoints in `my_ops.cpp` or `torch_binding.cpp` to debug custom ops

### Debug Configuration

For debugging C++ code, you may need to disable ptrace restrictions:

```bash
echo 0 | sudo tee /proc/sys/kernel/yama/ptrace_scope
```

## Requirements

- Python 3.x
- PyTorch (CPU version)
- NumPy
- CMake
- C++ compiler with C++14 support
- GDB (for debugging)

## Notes

- This demo uses PyTorch's C++ extension API
- The custom operations are simple mathematical functions (add_one, mul_two, sub_three)
- VS Code configuration is included for both Python and C++ debugging