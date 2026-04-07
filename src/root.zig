const std = @import("std");

pub const tensor = @import("tensor.zig");

// Re-export the public API at the top level for convenience
pub const Arr = tensor.Arr;
pub const Tensor = tensor.Tensor;
pub const Op = tensor.Op;
pub const backward = tensor.backward;
pub const mul = tensor.mul;
pub const mean = tensor.mean;
pub const relu = tensor.relu;
pub const logsoftmax = tensor.logsoftmax;
pub const matmul = tensor.matmul;
pub const randomNormal = tensor.randomNormal;
pub const kaimingUniform = tensor.kaimingUniform;
pub const kaimingInit = tensor.kaimingInit;

test {
    // pull in all tests from tensor.zig
    std.testing.refAllDecls(tensor);
}
