#pragma once
#include<torch/extension.h>

// Forward declarations of custom ops

void add_one(torch::Tensor input, torch::Tensor output);
void mul_two(torch::Tensor input, torch::Tensor output);
void sub_three(torch::Tensor input, torch::Tensor output);
