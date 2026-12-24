# fluxions

An experimental neural-network library in C++, inspired by [DyNet](https://github.com/clab/dynet)'s computation graphs.

The goal is to build a small library that trains real networks, where every layer from memory to gradients is short enough to read.

**Status:** Experimental. Tensors, parameters and memory pools work. It cannot train a network yet, because computation graphs and automatic differentiation are not written.

## Quickstart

You need a C++20 compiler, CMake 3.28+ and [GoogleTest](https://github.com/google/googletest). CMake downloads Eigen if it is not installed.

```sh
git clone https://github.com/fluxions-labs/fluxions
cd fluxions
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
./build/fluxions/linear_layer
```

On macOS, `brew install cmake googletest eigen` installs the tools. On Ubuntu, use `sudo apt install cmake g++ libgtest-dev libeigen3-dev`.

## Example

[examples/linear_layer.cpp](examples/linear_layer.cpp) computes `y = W * x + b` with trainable parameters:

```cpp
ParameterCollection model;
Parameter W = model.add_parameter(Dim(2, 3), "W");
Parameter b = model.add_parameter(Dim(2, 1), "b");

W.value() = Tensor(weights);
b.value() = Tensor(bias);

Tensor y = W.value() * Tensor(input) + b.value();
```

```text
parameters: 8
y shape:    {2,1}
y:
 8
18
```

## What works

| Part | Status |
| --- | --- |
| `Dim`: shapes with a separate batch size | Works |
| `Tensor`: arithmetic, matrix multiply, sum, mean, max, reshape, transpose | Works, on Eigen matrices |
| `Parameter` and `ParameterCollection`: shared values and gradients | Works |
| Aligned CPU memory pools | Works, not yet used by `Tensor` |
| `Device` abstraction | Header only, not built yet |
| Computation graph and automatic differentiation | Planned |
| Layers, losses and optimizers | Planned |

[docs/architecture.md](docs/architecture.md) covers the design and the planned layout.

## Limitations

- Tensors are two-dimensional, single precision and CPU only. `Dim` can describe a batch, but `Tensor` does not store one.
- Shape mismatches are caught by `assert`, so a build with `NDEBUG` does not check them.
- `reshape` reads values in column-major order, unlike NumPy's default.

## Contributing

See the [contributing guide](https://github.com/fluxions-labs/.github/blob/main/CONTRIBUTING.md). Design notes are in [fluxions/docs](fluxions/docs).

## License

[MIT](LICENSE)

fluxions is a [Fluxions Labs](https://github.com/fluxions-labs) project.
