#include <gtest/gtest.h>
#include <initializer_list>
#include <sstream>

#include "core/dim.h"
#include "core/tensor.h"
#include "params/parameter.h"

using namespace fluxions;

static Tensor make(int rows, int cols, std::initializer_list<float> v) {
    Matrix m(rows, cols);
    int i = 0;
    for (float x : v) { m(i / cols, i % cols) = x; ++i; }
    return Tensor(m);
}

TEST(DimTest, SizesAndTranspose) {
    Dim d(3, 4, 32);
    EXPECT_EQ(d.batch_size(), 12u);
    EXPECT_EQ(d.size(), 384u);
    EXPECT_EQ(d.transpose(), Dim(4, 3, 32));
    EXPECT_EQ(d.single_batch(), Dim(3, 4));
    EXPECT_NE(d, Dim(3, 4));
    std::ostringstream os;
    os << d;
    EXPECT_EQ(os.str(), "{3,4X32}");
}

TEST(TensorTest, StartsAtZero) {
    Tensor t(2, 3);
    EXPECT_EQ(t.dim(), Dim(2, 3));
    EXPECT_FLOAT_EQ(t.sum(), 0.0f);
}

TEST(TensorTest, MatmulOfNonSquareMatrices) {
    Tensor c = make(2, 3, {1, 2, 3, 4, 5, 6}) * make(3, 1, {1, 0, -1});
    EXPECT_EQ(c.dim(), Dim(2, 1));
    EXPECT_FLOAT_EQ(c.data()(0, 0), -2.0f);
    EXPECT_FLOAT_EQ(c.data()(1, 0), -2.0f);
}

TEST(TensorTest, ElementwiseOperations) {
    Tensor a = make(1, 2, {6, 8}), b = make(1, 2, {2, 4});
    EXPECT_FLOAT_EQ((a + b).sum(), 20.0f);
    EXPECT_FLOAT_EQ((a - b).sum(), 8.0f);
    EXPECT_FLOAT_EQ(a.mul(b).sum(), 44.0f);
    EXPECT_FLOAT_EQ(a.div(b).sum(), 5.0f);
}

TEST(TensorTest, ReductionsAndTranspose) {
    Tensor a = make(2, 3, {1, 2, 3, 4, 5, 6});
    EXPECT_FLOAT_EQ(a.mean(), 3.5f);
    EXPECT_FLOAT_EQ(a.max(), 6.0f);
    EXPECT_EQ(a.transpose().dim(), Dim(3, 2));
    EXPECT_FLOAT_EQ(a.transpose().data()(2, 0), 3.0f);
    EXPECT_EQ(a.reshape(3, 2).dim(), Dim(3, 2));
}

TEST(ParameterTest, CopiesShareStorage) {
    ParameterCollection model;
    Parameter p = model.add_parameter(Dim(1, 2), "p");
    Parameter copy = p;
    copy.value() = make(1, 2, {3, 4});
    EXPECT_FLOAT_EQ(p.value().sum(), 7.0f);
}

TEST(ParameterTest, GradientsAccumulateAndReset) {
    ParameterCollection model;
    Parameter p = model.add_parameter(Dim(1, 2), "p");
    p.accumulate_grad(make(1, 2, {1, 2}));
    p.accumulate_grad(make(1, 2, {1, 2}));
    EXPECT_FLOAT_EQ(p.grad().sum(), 6.0f);
    model.zero_grad();
    EXPECT_FLOAT_EQ(p.grad().sum(), 0.0f);
}

TEST(ParameterTest, FrozenParametersAreNotCounted) {
    ParameterCollection model;
    model.add_parameter(Dim(2, 3), "a");
    model.add_parameter(Dim(4, 1), "b").set_trainable(false);
    EXPECT_EQ(model.size(), 2);
    EXPECT_EQ(model.parameter_count(), 6);
}
