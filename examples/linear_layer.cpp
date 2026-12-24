// Computes y = W * x + b with trainable parameters.
#include <iostream>

#include "core/tensor.h"
#include "params/parameter.h"

using namespace fluxions;

int main() {
    ParameterCollection model;
    Parameter W = model.add_parameter(Dim(2, 3), "W");
    Parameter b = model.add_parameter(Dim(2, 1), "b");

    Matrix weights(2, 3), bias(2, 1), input(3, 1);
    weights << 1, 2, 3,
               4, 5, 6;
    bias << 10, 20;
    input << 1, 0, -1;

    W.value() = Tensor(weights);
    b.value() = Tensor(bias);

    Tensor y = W.value() * Tensor(input) + b.value();

    std::cout << "parameters: " << model.parameter_count() << "\n"
              << "y shape:    " << y.dim() << "\n"
              << "y:\n" << y.data() << "\n";
}
