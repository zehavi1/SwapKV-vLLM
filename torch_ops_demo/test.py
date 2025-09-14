import os
import torch

print(f"Python PID is {os.getpid()}")

# Load the compiled extension
torch.ops.load_library("./build/libmy_ops.so")

x = torch.tensor([1, 2, 3], dtype=torch.float32)
y = torch.empty_like(x)

# Run the custom ops
torch.ops.my_ops.add_one(x, y)
print("add_one:", y)       # Expected: [2., 3., 4.]

torch.ops.my_ops.mul_two(x, y)
print("mul_two:", y)       # Expected: [2., 4., 6.]

torch.ops.my_ops.sub_three(x, y)
print("sub_three:", y)     # Expected: [-2., -1., 0.]
