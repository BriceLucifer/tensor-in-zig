const std = @import("std");
const Allocator = std.mem.Allocator;

pub const MAX_PREVS = 3;
pub const MAX_ARGS = 5;

pub const Op = enum(i32) {
    none = -1,
    matmul = 0,
    mean = 1,
    mul = 2,
    relu = 3,
    logsoftmax = 4,
};

pub const Arr = struct {
    values: []f32,
    shape: []i32,
    strides: []i32,
    ndim: usize,
    size: usize,
    allocator: Allocator,

    pub fn initZeros(allocator: Allocator, shape: []const i32) !*Arr {
        const arr = try allocator.create(Arr);
        errdefer allocator.destroy(arr);

        arr.allocator = allocator;
        arr.ndim = shape.len;

        arr.shape = try allocator.dupe(i32, shape);
        errdefer allocator.free(arr.shape);

        arr.strides = try allocator.alloc(i32, shape.len);
        errdefer allocator.free(arr.strides);

        var size: usize = 1;
        var i: usize = shape.len;
        while (i > 0) {
            i -= 1;
            arr.strides[i] = @intCast(size);
            size *= @as(usize, @intCast(shape[i]));
        }
        arr.size = size;

        arr.values = try allocator.alloc(f32, size);
        @memset(arr.values, 0.0);

        return arr;
    }

    pub fn init(allocator: Allocator, data: []const f32, shape: []const i32) !*Arr {
        const arr = try initZeros(allocator, shape);
        @memcpy(arr.values, data);
        return arr;
    }

    pub fn deinit(self: *Arr) void {
        self.allocator.free(self.values);
        self.allocator.free(self.shape);
        self.allocator.free(self.strides);
        self.allocator.destroy(self);
    }
};

pub const Tensor = struct {
    data: *Arr,
    grad: *Arr,
    op: Op,
    prevs: [MAX_PREVS]?*Tensor,
    num_prevs: usize,
    allocator: Allocator,

    pub fn init(allocator: Allocator, data: []const f32, shape: []const i32) !*Tensor {
        const t = try allocator.create(Tensor);
        errdefer allocator.destroy(t);
        t.data = try Arr.init(allocator, data, shape);
        errdefer t.data.deinit();
        t.grad = try Arr.initZeros(allocator, shape);
        t.op = .none;
        t.num_prevs = 0;
        t.prevs = [_]?*Tensor{null} ** MAX_PREVS;
        t.allocator = allocator;
        return t;
    }

    pub fn initZeros(allocator: Allocator, shape: []const i32) !*Tensor {
        const t = try allocator.create(Tensor);
        errdefer allocator.destroy(t);
        t.data = try Arr.initZeros(allocator, shape);
        errdefer t.data.deinit();
        t.grad = try Arr.initZeros(allocator, shape);
        t.op = .none;
        t.num_prevs = 0;
        t.prevs = [_]?*Tensor{null} ** MAX_PREVS;
        t.allocator = allocator;
        return t;
    }

    pub fn deinit(self: *Tensor) void {
        self.data.deinit();
        self.grad.deinit();
        self.allocator.destroy(self);
    }

    pub fn print(self: *const Tensor) void {
        std.debug.print("Tensor(\n", .{});
        std.debug.print("\tdata: ", .{});
        for (self.data.values) |v| std.debug.print("{d:.6},", .{v});
        std.debug.print("\n\tshape: ", .{});
        for (self.data.shape) |s| std.debug.print("{d},", .{s});
        std.debug.print("\n\tgrad: ", .{});
        for (self.grad.values) |g| std.debug.print("{d:.6},", .{g});
        std.debug.print("\n)\n", .{});
    }
};

pub fn backward(t: *Tensor) void {
    switch (t.op) {
        .mul => mulBackward(t),
        .mean => meanBackward(t),
        .matmul => matmulBackward(t),
        .relu => reluBackward(t),
        .logsoftmax => logsoftmaxBackward(t),
        .none => {},
    }
    for (0..t.num_prevs) |i| {
        backward(t.prevs[i].?);
    }
}

// element-wise multiply
pub fn mul(allocator: Allocator, a: *Tensor, b: *Tensor) !*Tensor {
    const t = try Tensor.initZeros(allocator, a.data.shape);
    for (0..a.data.size) |i| {
        t.data.values[i] = a.data.values[i] * b.data.values[i];
    }
    t.op = .mul;
    t.num_prevs = 2;
    t.prevs[0] = a;
    t.prevs[1] = b;
    return t;
}

fn mulBackward(out: *Tensor) void {
    const a = out.prevs[0].?;
    const b = out.prevs[1].?;
    for (0..out.data.size) |i| {
        a.grad.values[i] += out.grad.values[i] * b.data.values[i];
        b.grad.values[i] += out.grad.values[i] * a.data.values[i];
    }
}

// mean over all elements -> scalar
pub fn mean(allocator: Allocator, t: *Tensor) !*Tensor {
    const m = try Tensor.initZeros(allocator, &[_]i32{1});
    var s: f32 = 0.0;
    for (t.data.values) |v| s += v;
    m.data.values[0] = s / @as(f32, @floatFromInt(t.data.size));
    m.op = .mean;
    m.num_prevs = 1;
    m.prevs[0] = t;
    return m;
}

fn meanBackward(out: *Tensor) void {
    const prev = out.prevs[0].?;
    for (0..prev.grad.size) |i| {
        prev.grad.values[i] += out.grad.values[0] / @as(f32, @floatFromInt(prev.data.size));
    }
}

// ReLU: max(0, x)
pub fn relu(allocator: Allocator, inp: *Tensor) !*Tensor {
    const t = try Tensor.initZeros(allocator, inp.data.shape);
    for (0..inp.data.size) |i| {
        t.data.values[i] = if (inp.data.values[i] > 0) inp.data.values[i] else 0;
    }
    t.op = .relu;
    t.num_prevs = 1;
    t.prevs[0] = inp;
    return t;
}

fn reluBackward(out: *Tensor) void {
    const prev = out.prevs[0].?;
    for (0..out.data.size) |i| {
        prev.grad.values[i] = if (prev.data.values[i] > 0) out.grad.values[i] else 0;
    }
}

// log-softmax over last axis; inp is (B, C)
pub fn logsoftmax(allocator: Allocator, inp: *Tensor) !*Tensor {
    const t = try Tensor.initZeros(allocator, inp.data.shape);
    const B: usize = @intCast(inp.data.shape[0]);
    const C: usize = @intCast(inp.data.shape[1]);
    const s0: usize = @intCast(inp.data.strides[0]);
    const s1: usize = @intCast(inp.data.strides[1]);

    for (0..B) |b| {
        // numerically stable: subtract max before exp
        var maxv = inp.data.values[b * s0];
        for (1..C) |c| {
            const pos = b * s0 + c * s1;
            if (maxv < inp.data.values[pos]) maxv = inp.data.values[pos];
        }
        var sumexp: f32 = 0.0;
        for (0..C) |c| {
            const pos = b * s0 + c * s1;
            sumexp += @exp(inp.data.values[pos] - maxv);
        }
        for (0..C) |c| {
            const pos = b * s0 + c * s1;
            t.data.values[pos] = inp.data.values[pos] - maxv - @log(sumexp);
        }
    }
    t.op = .logsoftmax;
    t.num_prevs = 1;
    t.prevs[0] = inp;
    return t;
}

fn logsoftmaxBackward(out: *Tensor) void {
    const prev = out.prevs[0].?;
    const B: usize = @intCast(out.data.shape[0]);
    const C: usize = @intCast(out.data.shape[1]);
    for (0..B) |b| {
        var gradsum: f32 = 0.0;
        for (0..C) |c| {
            gradsum += out.grad.values[b * C + c];
        }
        for (0..C) |c| {
            const pos = b * C + c;
            prev.grad.values[pos] += out.grad.values[pos] - @exp(out.data.values[pos]) * gradsum;
        }
    }
}

// matrix multiply: (P,Q) x (Q,R) = (P,R)
// SIMD lane width for f32.  The compiler maps this to NEON (ARM) or AVX2 (x86).
const VLEN = 8;
const Vec = @Vector(VLEN, f32);

// Accumulate one outer-product slice:  C[i, j..j+VLEN] += a_ik * B[k, j..j+VLEN]
// Assumes both B and C rows are contiguous (stride-1 on the column axis).
inline fn gemmRow(
    c_row: []f32,           // C[i, :]
    a_ik:  f32,             // scalar A[i,k]
    b_row: []const f32,     // B[k, :]
    R:     usize,
) void {
    const splat: Vec = @splat(a_ik);
    var j: usize = 0;
    // vectorised tail
    while (j + VLEN <= R) : (j += VLEN) {
        const bv: Vec = b_row[j..][0..VLEN].*;
        var cv: Vec = c_row[j..][0..VLEN].*;
        cv += splat * bv;
        c_row[j..][0..VLEN].* = cv;
    }
    // scalar remainder
    while (j < R) : (j += 1) {
        c_row[j] += a_ik * b_row[j];
    }
}

// (P,Q) × (Q,R) → (P,R)
// Loop order (i,k,j):  a[i,k] scalar reused across j;  b[k,:] and c[i,:] both contiguous.
pub fn matmul(allocator: Allocator, a: *Tensor, b: *Tensor) !*Tensor {
    const P: usize = @intCast(a.data.shape[0]);
    const Q: usize = @intCast(a.data.shape[1]);
    const R: usize = @intCast(b.data.shape[1]);
    const out_shape = [_]i32{ @intCast(P), @intCast(R) };
    const t = try Tensor.initZeros(allocator, &out_shape);

    // Stride constants hoisted out of inner loops.
    const a_s0: usize = @intCast(a.data.strides[0]); // == Q  (row stride)
    const a_s1: usize = @intCast(a.data.strides[1]); // == 1  (col stride)
    const b_s0: usize = @intCast(b.data.strides[0]); // == R

    for (0..P) |i| {
        const a_row = i * a_s0;
        const c_row = t.data.values[i * R ..][0..R];
        for (0..Q) |k| {
            const a_ik = a.data.values[a_row + k * a_s1];
            gemmRow(c_row, a_ik, b.data.values[k * b_s0 ..], R);
        }
    }
    t.op = .matmul;
    t.num_prevs = 2;
    t.prevs[0] = a;
    t.prevs[1] = b;
    return t;
}

fn matmulBackward(out: *Tensor) void {
    const a = out.prevs[0].?;
    const b = out.prevs[1].?;
    const P: usize = @intCast(a.data.shape[0]);
    const Q: usize = @intCast(a.data.shape[1]);
    const R: usize = @intCast(b.data.shape[1]);

    const b_s0: usize = @intCast(b.data.strides[0]); // == R

    // da = dc × b^T  →  da[i,j] += dc[i,k] * b[j,k]
    // Rewritten as outer-product loop (i,k,j):
    //   da[i, :] += dc[i,k] * b[k, :]   but b is (Q,R) not (R,Q)
    //   so da[i,j] += dc[i,k] * b[k,j]  which is just C=dc·b with Q cols → da shape (P,Q)?
    // Wait: da (P,Q), dc (P,R), b (Q,R).
    // da[i,j] = sum_k dc[i,k] * b[j,k]   ← b[j,k] = b.values[j*R + k]
    // Loop order (i,j,k) hoisting b_row = b[j,:]:
    for (0..P) |i| {
        const dc_row = out.grad.values[i * R ..][0..R];
        const da_row = a.grad.values[i * Q ..][0..Q];
        for (0..Q) |j| {
            const b_row = b.data.values[j * b_s0 ..][0..R];
            var dot: f32 = 0;
            var k: usize = 0;
            while (k + VLEN <= R) : (k += VLEN) {
                const dv: Vec = dc_row[k..][0..VLEN].*;
                const bv: Vec = b_row[k..][0..VLEN].*;
                dot += @reduce(.Add, dv * bv);
            }
            while (k < R) : (k += 1) dot += dc_row[k] * b_row[k];
            da_row[j] = dot;
        }
    }

    // db = a^T × dc  →  db[j,k] += a[i,j] * dc[i,k]
    // Loop order (i,j,k): db[j, :] += a[i,j] * dc[i, :]
    for (0..P) |i| {
        const a_row_off = i * @as(usize, @intCast(a.data.strides[0]));
        const dc_row    = out.grad.values[i * R ..][0..R];
        for (0..Q) |j| {
            const a_ij = a.data.values[a_row_off + j];
            gemmRow(b.grad.values[j * b_s0 ..][0..R], a_ij, dc_row, R);
        }
    }
}

// ---- random initialization helpers ----

// Box-Muller transform -> standard normal sample
pub fn randomNormal(rng: std.Random) f32 {
    const r1 = rng.float(f32);
    const r2 = rng.float(f32);
    return @sqrt(-2.0 * @log(r1)) * @cos(2.0 * std.math.pi * r2);
}

// Kaiming uniform initialisation (for ReLU)
pub fn kaimingUniform(rng: std.Random, fan_in: usize) f32 {
    const gain: f32 = @sqrt(2.0);
    const std_val = gain / @sqrt(@as(f32, @floatFromInt(fan_in)));
    const bound = @sqrt(3.0) * std_val;
    return -bound + rng.float(f32) * 2.0 * bound;
}

// Kaiming normal initialisation (for ReLU)
pub fn kaimingInit(rng: std.Random, fan_in: usize) f32 {
    const std_dev = @sqrt(2.0 / @as(f32, @floatFromInt(fan_in)));
    return randomNormal(rng) * std_dev;
}

// ---- tests ----

test "Arr initZeros shape and strides" {
    const allocator = std.testing.allocator;
    const shape = [_]i32{ 2, 3 };
    const arr = try Arr.initZeros(allocator, &shape);
    defer arr.deinit();

    try std.testing.expectEqual(@as(usize, 2), arr.ndim);
    try std.testing.expectEqual(@as(usize, 6), arr.size);
    try std.testing.expectEqual(@as(i32, 3), arr.strides[0]);
    try std.testing.expectEqual(@as(i32, 1), arr.strides[1]);
    for (arr.values) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}

test "matmul forward" {
    const allocator = std.testing.allocator;
    // a = [[1,2],[3,4]]  b = [[5,6],[7,8]]
    // c = [[1*5+2*7, 1*6+2*8],[3*5+4*7, 3*6+4*8]] = [[19,22],[43,50]]
    const a_data = [_]f32{ 1, 2, 3, 4 };
    const b_data = [_]f32{ 5, 6, 7, 8 };
    const shape = [_]i32{ 2, 2 };
    const a = try Tensor.init(allocator, &a_data, &shape);
    defer a.deinit();
    const b = try Tensor.init(allocator, &b_data, &shape);
    defer b.deinit();

    const c = try matmul(allocator, a, b);
    defer c.deinit();

    try std.testing.expectEqual(@as(f32, 19), c.data.values[0]);
    try std.testing.expectEqual(@as(f32, 22), c.data.values[1]);
    try std.testing.expectEqual(@as(f32, 43), c.data.values[2]);
    try std.testing.expectEqual(@as(f32, 50), c.data.values[3]);
}

test "relu forward and backward" {
    const allocator = std.testing.allocator;
    const data = [_]f32{ -2, 0, 3, -1, 5, -0.5 };
    const shape = [_]i32{ 2, 3 };
    const inp = try Tensor.init(allocator, &data, &shape);
    defer inp.deinit();

    const out = try relu(allocator, inp);
    defer out.deinit();

    try std.testing.expectEqual(@as(f32, 0), out.data.values[0]);
    try std.testing.expectEqual(@as(f32, 0), out.data.values[1]);
    try std.testing.expectEqual(@as(f32, 3), out.data.values[2]);
    try std.testing.expectEqual(@as(f32, 0), out.data.values[3]);
    try std.testing.expectEqual(@as(f32, 5), out.data.values[4]);
    try std.testing.expectEqual(@as(f32, 0), out.data.values[5]);

    // set upstream grad to all 1s and backprop
    @memset(out.grad.values, 1.0);
    reluBackward(out);

    try std.testing.expectEqual(@as(f32, 0), inp.grad.values[0]); // x<0 -> 0
    try std.testing.expectEqual(@as(f32, 0), inp.grad.values[1]); // x==0 -> 0
    try std.testing.expectEqual(@as(f32, 1), inp.grad.values[2]); // x>0  -> 1
}

test "mean forward and backward" {
    const allocator = std.testing.allocator;
    const data = [_]f32{ 1, 2, 3, 4 };
    const shape = [_]i32{4};
    const inp = try Tensor.init(allocator, &data, &shape);
    defer inp.deinit();

    const m = try mean(allocator, inp);
    defer m.deinit();

    try std.testing.expectApproxEqAbs(@as(f32, 2.5), m.data.values[0], 1e-6);

    m.grad.values[0] = 1.0;
    meanBackward(m);
    for (inp.grad.values) |g| {
        try std.testing.expectApproxEqAbs(@as(f32, 0.25), g, 1e-6);
    }
}
