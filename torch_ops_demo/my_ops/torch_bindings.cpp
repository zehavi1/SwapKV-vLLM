#include <torch/extension.h>
#include "my_ops.h"

// Register the functions as custom ops
TORCH_LIBRARY(my_ops, m) {
    m.def("add_one(Tensor input, Tensor output) -> ()");
    m.impl("add_one", torch::kCPU, &add_one);

    m.def("mul_two(Tensor input, Tensor output) -> ()");
    m.impl("mul_two", torch::kCPU, &mul_two);

    m.def("sub_three(Tensor input, Tensor output) -> ()");
    m.impl("sub_three", torch::kCPU, &sub_three);
}
