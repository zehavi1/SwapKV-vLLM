#include "my_ops.h"

// Implementation of the custom ops

void add_one(torch::Tensor input, torch::Tensor output) {
    output.copy_(input + 1);
}

void mul_two(torch::Tensor input, torch::Tensor output) {
    output.copy_(input * 2);
}

void sub_three(torch::Tensor input, torch::Tensor output) {
    output.copy_(input - 3);
}
