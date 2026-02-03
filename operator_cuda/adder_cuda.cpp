/*
All contributions by LY:
Copyright (c) 2020 LY
All rights reserved.
*/
#include <torch/extension.h>
#include <pybind11/pybind11.h>

void ADDER_CONV_GPU(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor y,
    torch::Tensor type,
    int numOps);


void ADDER_BACKWARD_GPU(
    torch::Tensor grad_y,
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor grad_w,
    torch::Tensor grad_i,
    torch::Tensor type);

#define CHECK_CUDA(x) AT_ASSERTM(x.type().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) AT_ASSERTM(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

void OP_CONV(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor y,
    torch::Tensor type,
    int numOps)
{
    CHECK_INPUT(x);
    CHECK_INPUT(w);
    CHECK_INPUT(y);

    ADDER_CONV_GPU(x, w, y, type, numOps);
}

void OP_BACKWARD(torch::Tensor grad_y,
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor grad_w,
    torch::Tensor grad_i,
    torch::Tensor type)
{
    CHECK_INPUT(grad_y);
    CHECK_INPUT(x);
    CHECK_INPUT(w);
    CHECK_INPUT(grad_w);
    CHECK_INPUT(grad_i);
    ADDER_BACKWARD_GPU(grad_y, x, w, grad_w, grad_i, type);
}


PYBIND11_MODULE(operator_cuda, m) {
    m.def("OP_CONV", &OP_CONV, "ADDER_CONV kernel(CUDA)");
    m.def("OP_BACKWARD", &OP_BACKWARD, "ADDER_BACKWARD kernel(CUDA)");

}