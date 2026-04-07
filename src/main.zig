// MLP for MNIST digit classification
// Architecture: 784 -> 128 (ReLU) -> 10 (LogSoftmax)
//
// 1. Download data:   uv run download_mnist.py
// 2. Train:           zig build run -Doptimize=ReleaseFast

const std = @import("std");
const tz = @import("zensor");

const N_TRAIN = 60_000;
const N_TEST = 10_000;
const IN = 784;
const HIDDEN = 128;
const OUT = 10;
const BATCH = 128;
const LR: f32 = 0.005;
const ITERS = 10_000;

// ── CSV loader ────────────────────────────────────────────────────────────
// Each row: 784 pixel floats (normalized [-1,1])  +  10 negated one-hot floats
fn loadCsv(x: *tz.Tensor, y: *tz.Tensor, path: []const u8, n: usize) !void {
    const file = try std.fs.cwd().openFile(path, .{});
    defer file.close();

    // readerStreaming: sequential read, no lseek — correct for CSV parsing
    var read_buf: [16_384]u8 = undefined;
    var rdr_raw = file.readerStreaming(&read_buf);
    var loaded: usize = 0;

    while (loaded < n) {
        // takeDelimiter returns ?[]u8 slice into the reader's internal buffer
        const raw = (try rdr_raw.interface.takeDelimiter('\n')) orelse break;
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;

        var it = std.mem.splitScalar(u8, line, ',');
        for (0..IN) |i| {
            const tok = it.next() orelse return error.CsvFormatError;
            x.data.values[loaded * IN + i] = try std.fmt.parseFloat(f32, tok);
        }
        for (0..OUT) |i| {
            const tok = it.next() orelse return error.CsvFormatError;
            y.data.values[loaded * OUT + i] = try std.fmt.parseFloat(f32, tok);
        }
        loaded += 1;
    }
    if (loaded < n) return error.NotEnoughData;
}

// ── Random mini-batch sampler ─────────────────────────────────────────────
fn sampleBatch(
    bx: *tz.Tensor,
    by: *tz.Tensor,
    x: *tz.Tensor,
    y: *tz.Tensor,
    rng: std.Random,
    used: []bool, // scratch buffer, length >= N_TRAIN
) void {
    const n: usize = @intCast(x.data.shape[0]);
    @memset(used[0..n], false);
    for (0..BATCH) |i| {
        // rejection-sample a fresh index
        var idx: usize = rng.intRangeLessThan(usize, 0, n);
        while (used[idx]) : (idx = rng.intRangeLessThan(usize, 0, n)) {}
        used[idx] = true;
        @memcpy(bx.data.values[i * IN ..][0..IN], x.data.values[idx * IN ..][0..IN]);
        @memcpy(by.data.values[i * OUT ..][0..OUT], y.data.values[idx * OUT ..][0..OUT]);
    }
}

// ── Full evaluation: returns 10×10 confusion matrix ──────────────────────
// conf[true][pred] = count
fn evalConfusion(
    xd: *tz.Tensor,
    yd: *tz.Tensor,
    w1: *tz.Tensor,
    w2: *tz.Tensor,
    alloc: std.mem.Allocator,
    n: usize,
) ![OUT][OUT]usize {
    const EVAL_BS: usize = 1_000;
    var conf = std.mem.zeroes([OUT][OUT]usize);
    var done: usize = 0;

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();

    while (done < n) {
        defer _ = arena.reset(.retain_capacity);
        const a = arena.allocator();
        const bs = @min(EVAL_BS, n - done);

        const bx = try tz.Tensor.initZeros(a, &[_]i32{ @intCast(bs), IN });
        @memcpy(bx.data.values, xd.data.values[done * IN ..][0 .. bs * IN]);

        const h1 = try tz.matmul(a, bx, w1);
        const r1 = try tz.relu(a, h1);
        const logits = try tz.matmul(a, r1, w2);

        for (0..bs) |i| {
            var max_v = logits.data.values[i * OUT];
            var pred: usize = 0;
            for (1..OUT) |j| {
                if (logits.data.values[i * OUT + j] > max_v) {
                    max_v = logits.data.values[i * OUT + j];
                    pred = j;
                }
            }
            var min_v = yd.data.values[(done + i) * OUT];
            var label: usize = 0;
            for (1..OUT) |j| {
                if (yd.data.values[(done + i) * OUT + j] < min_v) {
                    min_v = yd.data.values[(done + i) * OUT + j];
                    label = j;
                }
            }
            conf[label][pred] += 1;
        }
        done += bs;
    }
    return conf;
}

// ── Print classification report from confusion matrix ─────────────────────
fn printReport(conf: [OUT][OUT]usize, n: usize) void {
    // per-class counts
    var class_total = [_]usize{0} ** OUT;
    var class_correct = [_]usize{0} ** OUT;
    var total_correct: usize = 0;
    for (0..OUT) |t| {
        for (0..OUT) |p| {
            class_total[t] += conf[t][p];
            if (t == p) {
                class_correct[t] += conf[t][p];
                total_correct += conf[t][p];
            }
        }
    }

    // per-class accuracy
    std.debug.print("\n── Per-class accuracy ─────────────────\n", .{});
    for (0..OUT) |c| {
        const pct = if (class_total[c] > 0)
            100.0 * @as(f32, @floatFromInt(class_correct[c])) / @as(f32, @floatFromInt(class_total[c]))
        else
            0.0;
        const bar_len: usize = @intFromFloat(pct / 2.0); // max 50 chars
        std.debug.print("  digit {d}  {d:>4}/{d}  {d:>5.1}%  |", .{
            c, class_correct[c], class_total[c], pct,
        });
        for (0..bar_len) |_| std.debug.print("█", .{});
        std.debug.print("\n", .{});
    }
    std.debug.print("  overall  {d}/{d}  {d:.2}%\n", .{
        total_correct,                                                               n,
        100.0 * @as(f32, @floatFromInt(total_correct)) / @as(f32, @floatFromInt(n)),
    });

    // confusion matrix
    std.debug.print("\n── Confusion matrix (rows=true, cols=pred) ─\n", .{});
    std.debug.print("     ", .{});
    for (0..OUT) |p| std.debug.print("{d:>5}", .{p});
    std.debug.print("\n", .{});
    for (0..OUT) |t| {
        std.debug.print("  {d}  ", .{t});
        for (0..OUT) |p| {
            if (t == p) {
                std.debug.print("\x1b[32m{d:>5}\x1b[0m", .{conf[t][p]}); // green diagonal
            } else if (conf[t][p] > 0) {
                std.debug.print("{d:>5}", .{conf[t][p]});
            } else {
                std.debug.print("    .", .{});
            }
        }
        std.debug.print("\n", .{});
    }
}

// ── Prediction log: ASCII art + target vs predicted ──────────────────────
// Shows `n_show` samples: half correctly predicted, half mistakes.
fn logPredictions(
    x_data: *tz.Tensor,
    y_data: *tz.Tensor,
    w1: *tz.Tensor,
    w2: *tz.Tensor,
    alloc: std.mem.Allocator,
    n_show: usize,
) !void {
    const EVAL_BS: usize = 1_000;
    const n = @as(usize, @intCast(x_data.data.shape[0]));

    // Collect (sample_idx, true_label, pred_label, max_prob) for all samples.
    const Entry = struct { idx: usize, true: usize, pred: usize, prob: f32 };
    var hits = try std.ArrayList(Entry).initCapacity(alloc, n_show);
    var misses = try std.ArrayList(Entry).initCapacity(alloc, n_show);
    defer hits.deinit(alloc);
    defer misses.deinit(alloc);

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    var done: usize = 0;

    while (done < n) {
        defer _ = arena.reset(.retain_capacity);
        const a = arena.allocator();
        const bs = @min(EVAL_BS, n - done);

        const bx = try tz.Tensor.initZeros(a, &[_]i32{ @intCast(bs), IN });
        @memcpy(bx.data.values, x_data.data.values[done * IN ..][0 .. bs * IN]);
        const logits = try tz.matmul(a, try tz.relu(a, try tz.matmul(a, bx, w1)), w2);

        for (0..bs) |i| {
            const row = logits.data.values[i * OUT ..][0..OUT];
            // softmax for confidence
            var max_v = row[0];
            var pred: usize = 0;
            for (1..OUT) |j| if (row[j] > max_v) {
                max_v = row[j];
                pred = j;
            };
            var sum_e: f32 = 0;
            var probs: [OUT]f32 = undefined;
            for (0..OUT) |j| {
                probs[j] = @exp(row[j] - max_v);
                sum_e += probs[j];
            }
            for (&probs) |*p| p.* /= sum_e;

            // true label = argmin of negated one-hot
            var min_v = y_data.data.values[(done + i) * OUT];
            var label: usize = 0;
            for (1..OUT) |j| if (y_data.data.values[(done + i) * OUT + j] < min_v) {
                min_v = y_data.data.values[(done + i) * OUT + j];
                label = j;
            };

            const e = Entry{ .idx = done + i, .true = label, .pred = pred, .prob = probs[pred] };
            if (pred == label) {
                if (hits.items.len < n_show / 2) try hits.append(alloc, e);
            } else {
                if (misses.items.len < n_show - n_show / 2) try misses.append(alloc, e);
            }
            if (hits.items.len >= n_show / 2 and misses.items.len >= n_show - n_show / 2) break;
        }
        done += bs;
        if (hits.items.len >= n_show / 2 and misses.items.len >= n_show - n_show / 2) break;
    }

    // Render each selected sample
    const all = try std.mem.concat(alloc, Entry, &.{ hits.items, misses.items });
    defer alloc.free(all);

    std.debug.print("\n── Prediction log ({} correct  {} wrong) ─────────────\n", .{ hits.items.len, misses.items.len });

    for (all) |e| {
        const img = x_data.data.values[e.idx * IN ..][0..IN];
        const ok = e.pred == e.true;
        const color = if (ok) "\x1b[32m" else "\x1b[31m";
        std.debug.print("\n  sample {:>5}  true={d}  pred={s}{d}\x1b[0m  conf={d:.1}%\n", .{ e.idx, e.true, color, e.pred, e.prob * 100.0 });

        // 28×28 ASCII art; each pixel → 2 chars wide so it looks square
        for (0..28) |row| {
            std.debug.print("  ", .{});
            for (0..28) |col| {
                const v = img[row * 28 + col]; // [-1, 1]; -1=background, +1=stroke
                const shade: []const u8 = if (v < -0.5) "  " else if (v < 0.0) "░░" else if (v < 0.5) "▒▒" else "██";
                std.debug.print("{s}", .{shade});
            }
            std.debug.print("\n", .{});
        }
    }
}

// ── main ──────────────────────────────────────────────────────────────────
pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const base = gpa.allocator();

    // Arena for intermediate computation-graph tensors; reset each iteration.
    var iter_arena = std.heap.ArenaAllocator.init(base);
    defer iter_arena.deinit();

    // ── Load data ─────────────────────────────────────────────────────────
    std.debug.print("Loading train set ({} samples)…\n", .{N_TRAIN});
    const x = try tz.Tensor.initZeros(base, &[_]i32{ N_TRAIN, IN });
    defer x.deinit();
    const y = try tz.Tensor.initZeros(base, &[_]i32{ N_TRAIN, OUT });
    defer y.deinit();
    try loadCsv(x, y, "data/mnist_train.csv", N_TRAIN);

    std.debug.print("Loading test set ({} samples)…\n", .{N_TEST});
    const x_test = try tz.Tensor.initZeros(base, &[_]i32{ N_TEST, IN });
    defer x_test.deinit();
    const y_test = try tz.Tensor.initZeros(base, &[_]i32{ N_TEST, OUT });
    defer y_test.deinit();
    try loadCsv(x_test, y_test, "data/mnist_test.csv", N_TEST);

    // ── Init weights (Kaiming uniform) ────────────────────────────────────
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();

    const w1 = try tz.Tensor.initZeros(base, &[_]i32{ IN, HIDDEN });
    defer w1.deinit();
    const w2 = try tz.Tensor.initZeros(base, &[_]i32{ HIDDEN, OUT });
    defer w2.deinit();

    for (w1.data.values) |*v| v.* = tz.kaimingUniform(rng, IN);
    for (w2.data.values) |*v| v.* = tz.kaimingUniform(rng, HIDDEN);

    // ── Pre-allocate batch buffers and scratch ────────────────────────────
    const bx = try tz.Tensor.initZeros(base, &[_]i32{ BATCH, IN });
    defer bx.deinit();
    const by = try tz.Tensor.initZeros(base, &[_]i32{ BATCH, OUT });
    defer by.deinit();
    const used = try base.alloc(bool, N_TRAIN);
    defer base.free(used);

    // ── Training loop ─────────────────────────────────────────────────────
    std.debug.print(
        "Training: iters={}, batch={}, lr={d}, hidden={}\n",
        .{ ITERS, BATCH, LR, HIDDEN },
    );

    const t_start = std.time.milliTimestamp();

    for (0..ITERS) |iter| {
        // All tensors allocated below live only for this iteration.
        defer _ = iter_arena.reset(.retain_capacity);
        const ia = iter_arena.allocator();

        sampleBatch(bx, by, x, y, rng, used);

        // Forward pass:  bx -> h1 -> r1 -> h2 -> ls -> m -> loss
        const h1 = try tz.matmul(ia, bx, w1);
        const r1 = try tz.relu(ia, h1);
        const h2 = try tz.matmul(ia, r1, w2);
        const ls = try tz.logsoftmax(ia, h2);
        const m = try tz.mul(ia, ls, by);
        const loss = try tz.mean(ia, m);

        // Backward pass
        loss.grad.values[0] = 1.0;
        tz.backward(loss);

        if (iter % 100 == 0) {
            std.debug.print("iter {:>5}  loss = {d:.6}\n", .{ iter, loss.data.values[0] });
        }

        // SGD update
        for (w1.data.values, w1.grad.values) |*w, g| w.* -= g * LR;
        for (w2.data.values, w2.grad.values) |*w, g| w.* -= g * LR;
        @memset(w1.grad.values, 0.0);
        @memset(w2.grad.values, 0.0);
    }

    const elapsed_s = @as(f64, @floatFromInt(std.time.milliTimestamp() - t_start)) / 1000.0;
    std.debug.print("Training time: {d:.2}s\n", .{elapsed_s});

    // ── Evaluate + verify ─────────────────────────────────────────────────
    std.debug.print("Evaluating on test set…\n", .{});
    const conf = try evalConfusion(x_test, y_test, w1, w2, base, N_TEST);
    printReport(conf, N_TEST);

    try logPredictions(x_test, y_test, w1, w2, base, 10);
}
