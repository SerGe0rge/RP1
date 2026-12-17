"""Training step: train the CNN on the 1Mb training instances yay"""
"""chr 8: validation, chr9: test, rest: training"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import tensorflow as tf
from tensorflow.keras import layers, models

VAL_CHROM = "chr8"
TEST_CHROM = "chr9"
SEED = 9
BATCH_SIZE = 1 ### 1 Mb instances
MAX_EPOCHS = 30 # max training runs; the cosine learning rate schedule ends here
PATIENCE = 10 # epochs without validation loss improvement before stopping
TARGETS = ["donor_plus", "acceptor_plus", "donor_minus", "acceptor_minus"]
N_SEGMENTS = 8 # segments per instance
POSITIONAL_WEIGHT = 10.0 # weight of the positional term: where the sites are matters more than totals
# target transform per base
TARGET_SCALE = 2.0
TARGET_POWER = 0.75
SOFT_CLIP = 10.0

COUNT_CAP = None
# start at the mean transformed segment total (16.84) per base; use -9.88 if COUNT_CAP = 20.0
OUTPUT_BIAS = -8.91
NORM = "layer" # "layer" here
RC_PROB = 0.5
PEAK_LR = 0.001
WARMUP_STEPS = 1000
WEIGHT_DECAY = 0.05
GLOBAL_CLIPNORM = None # off until the probe shows our gradient norms; set with --clipnorm
DROPOUT = 0.1 # SpatialDropout1D rate in each residual branch
EMA_MOMENTUM = 0.999
ATAC_FLOOR = 1
# bases this close to an instance edge see zero padding through the +/-4,104 bp context, so they leave the loss
EDGE = 4104
# --no-atac (the DNA-only twin): set from the command line in main(); read_instance then zeroes the ATAC input
# after the floor. It is the only place the ATAC column is read, so training, validation and the probe all see zeros.
NO_ATAC = False
# --site-mask: {chrom: (1-based positions, channel indices)} from low_read_sites.tsv
# Masked, not zeroed, so a real but rarely seen site is never taught as a negative. The mask is per base, so a base also
# holding reads in another, unlisted channel stays in (54 training bases with 119,767 kept reads). Set in main(); empty = off
LOW_READ_SITES = {}

def soft_cap(x, cap):
    # linear up to cap, then log growth (from George's loss file)
    return tf.minimum(x, cap) + tf.math.log1p(tf.nn.relu(x - cap))

def transform_targets(reads):
    # (reads / 2) ^ 0.75, then soft clip above 10; 0 stays 0
    u = tf.pow(reads / TARGET_SCALE, TARGET_POWER)
    return tf.where(u > SOFT_CLIP, 2.0 * tf.sqrt(SOFT_CLIP * tf.maximum(u, SOFT_CLIP)) - SOFT_CLIP, u)

def untransform(u):
    # back to reads (for metrics and plots)
    u = tf.convert_to_tensor(u, tf.float32)
    u = tf.where(u > SOFT_CLIP, tf.square(u + SOFT_CLIP) / (4.0 * SOFT_CLIP), u)
    return TARGET_SCALE * tf.pow(tf.maximum(u, 0.0), 1.0 / TARGET_POWER)

def segments(x, n_segments):
    # (B, L, 4) -> (B, n_segments, L // n_segments, 4); extra bases at the end are dropped
    shape = tf.shape(x)
    seg_len = shape[1] // n_segments
    return tf.reshape(x[:, : n_segments * seg_len], (shape[0], n_segments, seg_len, shape[2]))

def masked(y_true, y_pred, sample_weight, dtype):
    # sample_weight is the mask (B, L), 1 = keep: masked bases count as 0 in both target and prediction
    y_true = tf.cast(y_true, dtype)
    y_pred = tf.cast(y_pred, dtype)
    if sample_weight is not None:
        keep = tf.cast(sample_weight, dtype)[..., None]
        y_true, y_pred = y_true * keep, y_pred * keep
    return y_true, y_pred

def loss_parts(y_true, y_pred, n_segments, count_cap):
    # y_true in reads, y_pred on transformed scale; returns (total, positional), one value per instance
    target = segments(transform_targets(y_true), n_segments) # (B, segments, positions, 4)
    pred = segments(y_pred, n_segments)
    total_true = tf.reduce_sum(target, axis = 2) # (B, segments, 4)
    if count_cap is not None:
        total_true = soft_cap(total_true, count_cap)
    total_pred = tf.reduce_sum(pred, axis = 2)
    total = total_pred - total_true * tf.math.log(total_pred + 1e-7) - (total_true - total_true * tf.math.log(total_true + 1e-7))
    share = pred / (total_pred[:, :, None] + 1e-7) # predicted share of the segment at each position
    positional = -tf.reduce_sum(target * tf.math.log(share + 1e-7), axis = 2) # never capped
    return tf.reduce_mean(total, axis = [1, 2]), tf.reduce_mean(positional, axis = [1, 2])

@tf.keras.utils.register_keras_serializable(package = "scCNN")
class PoissonMultinomialLoss(tf.keras.losses.Loss):
    def __init__(self, n_segments = N_SEGMENTS, positional_weight = POSITIONAL_WEIGHT, count_cap = COUNT_CAP, **kwargs):
        super().__init__(**kwargs)
        self.n_segments = n_segments
        self.positional_weight = positional_weight
        self.count_cap = count_cap

    def call(self, y_true, y_pred):
        # y_true = reads, y_pred >= 0 (softplus, transformed scale); masked bases already 0
        total, positional = loss_parts(y_true, y_pred, self.n_segments, self.count_cap)
        return total + self.positional_weight * positional # Keras then takes the mean over the batch

    def __call__(self, y_true, y_pred, sample_weight = None):
        # Keras would multiply the reduced loss by sample_weight, so the mask is used here and no weight is passed on
        y_true, y_pred = masked(y_true, y_pred, sample_weight, self.dtype)
        return super().__call__(y_true, y_pred)

    def get_config(self):
        return {**super().get_config(), "n_segments": self.n_segments, "positional_weight": self.positional_weight, "count_cap": self.count_cap}

# The two loss terms logged on their own (history.csv: total, positional and their val_ columns);
# loss = total + 10 x positional
@tf.keras.utils.register_keras_serializable(package = "scCNN")
class LossPart(tf.keras.metrics.Mean):
    def __init__(self, part = "positional", n_segments = N_SEGMENTS, count_cap = COUNT_CAP, name = None, **kwargs):
        super().__init__(name = name or part, **kwargs)
        self.part = part
        self.n_segments = n_segments
        self.count_cap = count_cap

    def update_state(self, y_true, y_pred, sample_weight = None):
        y_true, y_pred = masked(y_true, y_pred, sample_weight, self.dtype)
        total, positional = loss_parts(y_true, y_pred, self.n_segments, self.count_cap)
        return super().update_state(positional if self.part == "positional" else total)

    def get_config(self):
        return {**super().get_config(), "part": self.part, "n_segments": self.n_segments, "count_cap": self.count_cap}

# Metrics on the log1p scale, mean over the 4 channels (the mask weights them per base)
# prediction turned back into reads first so they compare with earlier runs
@tf.keras.utils.register_keras_serializable(package = "scCNN")
def mae_log1p(y_true, y_pred):
    return tf.reduce_mean(tf.abs(tf.math.log1p(untransform(y_pred)) - tf.math.log1p(y_true)), axis = -1)

@tf.keras.utils.register_keras_serializable(package = "scCNN")
def mse_log1p(y_true, y_pred):
    return tf.reduce_mean(tf.square(tf.math.log1p(untransform(y_pred)) - tf.math.log1p(y_true)), axis = -1)

def activate(x, activation):
    if activation.lower() == "gelu":
        return layers.Activation(tf.keras.activations.gelu)(x)
    if activation.lower() in ["silu", "swish"]:
        return layers.Activation(tf.keras.activations.swish)(x)
    return layers.Activation(activation)(x)

def modulated_norm(x, atac_features, num_filters, i):
    # normalise the DNA features, then let ATAC scale and shift them at each base: norm(x) x (1 + scale) + shift.
    # Both 1x1 convs start at zero, so the untrained model is sequence only and ATAC 0 never silences the sequence.
    if NORM == "batch":
        normed = layers.BatchNormalization(name = f"norm_{i}")(x)
    else:
        # no own scale/shift: the ATAC convs' biases already do that (AG2 drops it under FiLM too)
        normed = layers.LayerNormalization(center = False, scale = False, name = f"norm_{i}")(x)
    scale = layers.Conv1D(num_filters, kernel_size = 1, kernel_initializer = "zeros", name = f"atac_scale_{i}")(atac_features)
    shift = layers.Conv1D(num_filters, kernel_size = 1, kernel_initializer = "zeros", name = f"atac_shift_{i}")(atac_features)
    return normed * (1.0 + scale) + shift

# BUilding of the CNN
def build_CNNmodel(
    sequence_length = None, #anylenth
    num_filters = 256,
    kernel_sizes = (21,) + (3,) * 11,
    dilations = tuple(2 ** i for i in range(12)), # 1 to 2,048, doubling
    atac_filters = 64, # ATAC branch
    atac_kernel_sizes = (9,) + (3,) * 11, # grows with the DNA, so the ATAC context keeps up
    output_channels = 4,
    activation = "gelu",
    learning_rate = 0.001,
    optimizer_fn = None, # makes the optimizer from the built model (AdamW needs the variables to leave out)
    dropout = DROPOUT, # SpatialDropout1D rate at the end of each residual branch (0 = off)
    pointwise = True, # 1x1 conv after the dilated conv in each residual block
):
    # Inputs
    # DNA seq input: batch, seq_length, 4 = one hot encoding
    dna_input = layers.Input(shape = (sequence_length, 4), name = "dna_sequence")
    # Atac seq track input: batch, seq_length
    atac_input = layers.Input(shape = (sequence_length, 1), name = "atac_signal")

    # ATAC branch: 12 dilated convs, skips around layers 2 to 12; layer i's output modulates DNA block i + 1.
    # Each block is modulated by ATAC features whose context, plus the DNA convs still to come, adds up to
    # 8,197 bp, so the ATAC context is 8,197 bp (+/-4,098) and the DNA context 8,209 bp (+/-4,104).
    a = atac_input
    atac_features = []
    for i, dilation in enumerate(dilations):
        h = layers.Conv1D(
            filters = atac_filters,
            kernel_size = atac_kernel_sizes[i],
            padding = "same",
            dilation_rate = dilation,
            name = f"atac_conv_layer_{i + 1}_dil_{dilation}",
        )(a)
        h = activate(h, activation)
        a = h if i == 0 else layers.Add()([a, h])
        atac_features.append(a)

    # DNA layer 1 (kernel 21) on the one-hot sequence, linear: it sets the 256 channels of the residual stream
    x = layers.Conv1D(
        filters = num_filters,
        kernel_size = kernel_sizes[0],
        padding = "same",
        dilation_rate = dilations[0],
        name = f"dilated_conv_layer_1_dil_{dilations[0]}",
    )(dna_input)

    # DNA layers 2 to 12 as pre-norm residual blocks: x + pointwise(GELU(dilated conv(GELU(norm(x) modulated by ATAC))))
    # The 1x1 conv (pointwise) is a feed-forward sublayer as in Basenji2 and Enformer: a second non-linearity per block
    # for local interpretation . It sees one position only, so the context does not change.
    for i in range(1, len(dilations)):
        h = activate(modulated_norm(x, atac_features[i - 1], num_filters, i), activation)
        h = layers.Conv1D(
            filters = num_filters,
            kernel_size = kernel_sizes[i],
            padding = "same",
            dilation_rate = dilations[i],
            name = f"dilated_conv_layer_{i + 1}_dil_{dilations[i]}",
        )(h)
        if pointwise:
            h = activate(h, activation)
            h = layers.Conv1D(
                filters = num_filters,
                kernel_size = 1,
                padding = "same",
                name = f"pointwise_conv_{i + 1}",
            )(h)
        if dropout > 0:
            # whole channels are dropped (not single positions, which are correlated after a conv); only on the branch, so the skip path stays intact
            h = layers.SpatialDropout1D(dropout, name = f"dropout_{i + 1}")(h)
        x = layers.Add()([x, h])

    # Output projection after a last modulated norm (needed in a pre-norm network)
    h = activate(modulated_norm(x, atac_features[-1], num_filters, len(dilations)), activation)
    output_signal = layers.Conv1D(
        filters = output_channels,
        kernel_size = 1,
        padding = "same",
        activation = "softplus", # counts are >= 0
        bias_initializer = tf.keras.initializers.Constant(OUTPUT_BIAS),
        name = "junction_usage_output",
    )(h)

    # Model def
    model = models.Model(inputs = [dna_input, atac_input], outputs = output_signal, name = "Junction_Predictor")

    # Poisson + multinomial loss compile; the two loss terms and the log1p metrics are weighted by the mask
    model.compile(
        optimizer = optimizer_fn(model) if optimizer_fn else tf.keras.optimizers.Adam(learning_rate = learning_rate),
        loss = PoissonMultinomialLoss(),
        weighted_metrics = [LossPart("total"), LossPart("positional"), mae_log1p, mse_log1p],
    )

    return model

def atac_floor(stored):
    # stored = log1p(coverage); kept as it is above the floor, 0 where coverage <= ATAC_FLOOR
    stored = np.asarray(stored, np.float32)
    coverage = np.rint(np.expm1(stored.astype(np.float64))) # whole fragments again
    return np.where(coverage > ATAC_FLOOR, stored, np.float32(0.0))

# Reading one instance as float32
def load_site_mask(path):
    # low_read_sites.tsv: chrom, pos (1-based), channel, reads, no header
    sites = pd.read_csv(path, sep = "\t", header = None, names = ["chrom", "pos", "channel", "reads"])
    channel = sites["channel"].map({name: i for i, name in enumerate(TARGETS)})
    if channel.isna().any():
        raise ValueError(f"unknown channel in {path}: {sorted(set(sites['channel'][channel.isna()]))}")
    sites["ch"] = channel.astype(int)
    return {chrom: (g["pos"].to_numpy(np.int64), g["ch"].to_numpy()) for chrom, g in sites.groupby("chrom")}

def read_instance(path):
    sites = LOW_READ_SITES.get(Path(path).name.split("_window")[0]) # files are named chr<N>_window<k>.parquet
    table = pq.read_table(path, columns = ["base", "atac", *TARGETS, "blacklist", "padding"] + (["pos"] if sites is not None else []))
    bases = table["base"].to_numpy().astype("S1").view(np.uint8)
    dna = (bases[:, None] == np.frombuffer(b"ACGT", np.uint8)).astype(np.float32)
    atac = atac_floor(table["atac"].to_numpy())[:, None]
    if NO_ATAC:
        atac = np.zeros_like(atac) # DNA-only twin: after the floor, so no ATAC value gets through
    # stored values are log1p(reads); back to reads in float64 so it is exact
    targets = np.expm1(np.stack([table[name].to_numpy() for name in TARGETS], axis = 1).astype(np.float64)).astype(np.float32)
    # mask: 1 = in the loss, 0 = blacklisted, padded or N base

    mask = ~(table["blacklist"].to_numpy() | table["padding"].to_numpy()) & (dna.sum(axis = 1) > 0)

    mask[:EDGE] = False
    mask[len(mask) - EDGE:] = False
    if sites is not None:
        pos = table["pos"].to_numpy().astype(np.int64)
        inside = (sites[0] >= pos[0]) & (sites[0] <= pos[-1]) # pos runs on by one per base, padding included
        listed = np.zeros(targets.shape, bool)
        listed[sites[0][inside] - pos[0], sites[1][inside]] = True
        # drop a base only if all its reads are listed ones
        mask &= ~(listed.any(axis = 1) & ~((targets > 0) & ~listed).any(axis = 1))
    return dna, atac, targets, mask.astype(np.float32)

# Split files for training (every instance trains except chr8 = validation and chr9 = test)
def split_files(index):
    chrom = index["chrom"]
    return {
        "train": index.loc[~chrom.isin([VAL_CHROM, TEST_CHROM]), "file"].tolist(),
        "val": index.loc[chrom == VAL_CHROM, "file"].tolist(),
    }

# BUild tf.data pipeline one element per file (ie one training instance per file, whole instances as ((dna, atac), targets, lossmask)).
# Reverse complement of a whole instance: flip the order, A<->T and C<->G (reversing ACGT), and swap strands
# (plus donor G of GT -> minus donor C of AC, same convention as our minus channels)
def reverse_complement(dna, atac, targets, mask):
    targets = tf.gather(tf.reverse(targets, [0]), [2, 3, 0, 1], axis = 1) # donor+ <-> donor-, acceptor+ <-> acceptor-
    return tf.reverse(dna, [0, 1]), tf.reverse(atac, [0]), targets, tf.reverse(mask, [0])

def make_dataset(paths, seed = None, rc_prob = 0.0):

    def load(path, coin):
        arrays = tf.numpy_function(lambda p: read_instance(p.decode()), [path], [tf.float32] * 4)
        shapes = [(None, 4), (None, 1), (None, 4), (None,)]
        dna, atac, targets, mask = (tf.ensure_shape(a, s) for a, s in zip(arrays, shapes, strict = True))
        flip = tf.cast(coin % 1000, tf.float32) < rc_prob * 1000 # coin from the seeded random dataset
        dna, atac, targets, mask = tf.cond(flip, lambda: reverse_complement(dna, atac, targets, mask),
                                           lambda: (dna, atac, targets, mask))
        return (dna, atac), targets, mask

    dataset = tf.data.Dataset.from_tensor_slices(paths)
    if seed is not None:
        dataset = dataset.shuffle(len(paths), seed = seed, reshuffle_each_iteration = True)
    # new coins each epoch but the same run to run (seeded); rc_prob 0 = never flipped (validation)
    coins = tf.data.Dataset.random(seed = (seed or 0) + 1, rerandomize_each_iteration = True)
    dataset = tf.data.Dataset.zip(dataset, coins)
    # every stage keeps length known; unknown length = Keras extra step per epoch
    dataset = dataset.map(load, num_parallel_calls = tf.data.AUTOTUNE).batch(BATCH_SIZE)
    return dataset.prefetch(tf.data.AUTOTUNE)


def make_optimizer(steps_per_epoch, clipnorm = GLOBAL_CLIPNORM):
    # AdamW, linear warmup to PEAK_LR then cosine decay to 0 at the last epoch (AG2: warmup then decay to 0)
    total = MAX_EPOCHS * steps_per_epoch
    warmup = min(WARMUP_STEPS, total // 2) # only shorter on tiny test sets
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate = 0.0,
        decay_steps = total - warmup,
        warmup_target = PEAK_LR,
        warmup_steps = warmup,
    )

    def optimizer_fn(model):
        optimizer = tf.keras.optimizers.AdamW(learning_rate = schedule, weight_decay = WEIGHT_DECAY, global_clipnorm = clipnorm,
                                              use_ema = True, ema_momentum = EMA_MOMENTUM)
        # no decay on biases (the -8.91 output bias would drift) or on the zero-start ATAC convs (decay = "ATAC doesn't matter")
        # (the pointwise kernels are decayed like the trunk: only their biases are left out)
        keep = [v for v in model.trainable_variables if v.name == "bias" or "atac_scale" in v.path or "atac_shift" in v.path]
        optimizer.exclude_from_weight_decay(var_list = keep)
        return optimizer
    return optimizer_fn

def constant_baseline(val):
    # baseline: same value at every base (the untrained level)
    # positional = flat profile, total = mean segment total; replaces zero-prediction (meaningless with this loss)
    loss_fn = PoissonMultinomialLoss()
    level = float(tf.nn.softplus(OUTPUT_BIAS))
    result = {name: tf.keras.metrics.Mean() for name in ["loss", "total", "positional", "mae", "mse"]}
    for _, targets, mask in val:
        const = tf.fill(tf.shape(targets), level)
        result["loss"].update_state(loss_fn(targets, const, sample_weight = mask), sample_weight = tf.shape(targets)[0])
        total, positional = loss_parts(*masked(targets, const, mask, tf.float32), N_SEGMENTS, COUNT_CAP)
        result["total"].update_state(total)
        result["positional"].update_state(positional)
        result["mae"].update_state(mae_log1p(targets, const), sample_weight = mask)
        result["mse"].update_state(mse_log1p(targets, const), sample_weight = mask)
    for name, metric in result.items():
        print(f"constant-prediction val_{name}: {float(metric.result()):.6g}", flush = True)

def gpu_name(gpu):
    # device name for the probe's messages, e.g. NVIDIA A100-SXM4-80GB; never stops the probe
    try:
        return tf.config.experimental.get_device_details(gpu).get("device_name", "unknown GPU")
    except (AttributeError, KeyError, RuntimeError, ValueError): # a name is only for the printout
        return "unknown GPU"

def probe(model, paths, steps, crop = None):
    # interactive test: a few real steps, prints time, loss parts, gradient norm and GPU memory
    # crop = only that many bases around the busiest base (CPU test: a whole 1 Mb step needs about 70 GB on CPU)
    model.optimizer.build(model.trainable_variables) # needed before tf.function
    @tf.function
    def step(dna, atac, targets, mask):
        with tf.GradientTape() as tape:
            pred = model([dna, atac], training = True)
            loss = model.loss(targets, pred, sample_weight = mask)
        grads = tape.gradient(loss, model.trainable_variables)
        model.optimizer.apply(grads, model.trainable_variables)
        total, positional = loss_parts(*masked(targets, pred, mask, tf.float32), N_SEGMENTS, COUNT_CAP)
        return loss, total[0], positional[0], tf.linalg.global_norm(grads)

    gpus = tf.config.list_physical_devices("GPU")
    print(f"probe: GPUs {gpus} {[gpu_name(gpu) for gpu in gpus]}", flush = True)
    norms = []
    for i, path in enumerate(paths[:steps], 1):
        dna, atac, targets, mask = read_instance(path)
        if crop:
            first = min(max(int(np.argmax(targets.sum(axis = 1))) - crop // 2, 0), len(mask) - crop)
            dna, atac, targets, mask = (a[first : first + crop] for a in (dna, atac, targets, mask))
        start = time.time()
        loss, total, positional, norm = step(dna[None], atac[None], targets[None], mask[None])
        norms.append(float(norm))
        print(f"probe step {i} {Path(path).name}: {time.time() - start:.2f} s, {int(targets.sum())} reads, "
              f"loss {float(loss):.4g}, total {float(total):.4g}, positional {float(positional):.4g}, "
              f"gradient norm {norms[-1]:.4g}", flush = True)
    print(f"probe gradient norm: median {np.median(norms):.4g}, 90th percentile {np.percentile(norms, 90):.4g}, "
          f"max {max(norms):.4g}", flush = True)
    if crop:
        print("probe suggested --clipnorm: none (cropped instances give smaller norms than 1 Mb ones, so leave clipping off)", flush = True)
    else:
        print(f"probe suggested --clipnorm {np.percentile(norms, 90):.3g} (90th percentile: clips only the spikes)", flush = True)
    if gpus:
        print(f"probe peak GPU memory: {tf.config.experimental.get_memory_info('GPU:0')['peak'] / 1e9:.1f} GB ({gpu_name(gpus[0])})", flush = True)
    print("PROBE DONE", flush = True)

# Global L2 norm of the kernels (not the biases) of each part of the network, written to <out>/norms.csv after every
# epoch (epoch -1 = the initial weights). It tells whether the regularisation shrinks the trunk or only moves the
# effective learning rate. It only reads weights, so the training is unchanged. Layers are chosen by name prefix.
NORM_GROUPS = {
    "dna_trunk": ("dilated_conv_layer_",), # DNA layers 1 to 12
    "atac_branch": ("atac_conv_layer_",),
    "atac_mod": ("atac_scale_", "atac_shift_"), # the 1x1 convs that scale and shift the DNA features
    "output": ("junction_usage_output",),
    "dna_pointwise": ("pointwise_conv_",), # the 11 1x1 convs of the DNA residual blocks (last column, so the earlier ones keep their place)
}

def kernel_norms(model):
    result = {}
    for group, prefixes in NORM_GROUPS.items():
        kernels = [layer.kernel.numpy().astype(np.float64) for layer in model.layers
                   if layer.name.startswith(prefixes) and hasattr(layer, "kernel")]
        if not kernels: # a renamed layer would otherwise log a silent 0
            raise ValueError(f"no layer with a kernel starts with {prefixes}")
        result[group] = float(np.sqrt(sum(np.sum(k ** 2) for k in kernels)))
    return result

class KernelNorms(tf.keras.callbacks.Callback):
    def __init__(self, path):
        super().__init__()
        self.path = Path(path)

    def write(self, epoch):
        norms = kernel_norms(self.model)
        with open(self.path, "a") as handle:
            handle.write(",".join([str(epoch), *(f"{norms[group]:.8g}" for group in NORM_GROUPS)]) + "\n")

    def on_train_begin(self, logs = None):
        self.path.parent.mkdir(parents = True, exist_ok = True)
        self.path.write_text(",".join(["epoch", *NORM_GROUPS]) + "\n")
        self.write(-1) # the initial weights, so the change can be seen from the start

    def on_epoch_end(self, epoch, logs = None):
        self.write(epoch)

# main options, dirs, etc. train on chr split, loss
def main() -> None:
    global NO_ATAC, LOW_READ_SITES
    parser = argparse.ArgumentParser(description = "Train the CNN")
    parser.add_argument("--instances", type = Path, default = Path("~/gshare/training_instances"))
    parser.add_argument("--out", type = Path, default = Path("~/scratch/first_train/baseline_probe_final"), help = "output folder (default %(default)s)")
    parser.add_argument("--probe", type = int, default = 0, help = "run N steps then stop (interactive test)")
    parser.add_argument("--crop", type = int, default = None, help = "probe on N bases of each instance (CPU)")
    parser.add_argument("--clipnorm", type = float, default = GLOBAL_CLIPNORM, help = "global gradient clip (from the probe)")
    parser.add_argument("--dropout", type = float, default = DROPOUT, help = "SpatialDropout1D rate in each residual branch")
    parser.add_argument("--no-atac", action = "store_true", help = "set the ATAC input to zero everywhere (DNA-only twin: same network, seed and schedule)")
    parser.add_argument("--site-mask", type = Path, default = None, help = "low_read_sites.tsv: these bases leave the loss (default off; the jobscript passes it)")
    args = parser.parse_args()
    LOW_READ_SITES = load_site_mask(args.site_mask.expanduser()) if args.site_mask else {} # always set, as NO_ATAC
    NO_ATAC = args.no_atac # always set, so a second main() in one process never inherits the first one's setting
    args.instances = args.instances.expanduser() # Path does not expand ~ by itself
    args.out = args.out.expanduser()

    tf.keras.utils.set_random_seed(SEED)

    files = split_files(pd.read_csv(args.instances / "index.tsv", sep = "\t"))
    if not files["train"] or not files["val"]:
        raise SystemExit("No training or val files in index.tsv")
    paths = {split: [str(args.instances / name) for name in names] for split, names in files.items()}

    model = build_CNNmodel(optimizer_fn = make_optimizer(len(paths["train"]), args.clipnorm), dropout = args.dropout)
    print(f"parameters: {model.count_params()}, target scale {TARGET_SCALE}, power {TARGET_POWER}, soft clip {SOFT_CLIP}, "
          f"count cap {COUNT_CAP}, norm {NORM}", flush = True)
    print(f"rc prob {RC_PROB}, AdamW peak lr {PEAK_LR}, warmup {WARMUP_STEPS}, epochs {MAX_EPOCHS}, "
          f"weight decay {WEIGHT_DECAY}, clipnorm {args.clipnorm}, dropout {args.dropout}", flush = True)
    print(f"positional weight {POSITIONAL_WEIGHT}, ATAC floor {ATAC_FLOOR}, edge mask {EDGE} bp, EMA momentum {EMA_MOMENTUM}, "
          f"no_atac {NO_ATAC}", flush = True)
    print(f"site mask {args.site_mask}: {sum(len(v[0]) for v in LOW_READ_SITES.values())} sites" if args.site_mask else "site mask off", flush = True)
    if args.probe:
        order = np.random.default_rng(SEED).permutation(len(paths["train"]))
        probe(model, [paths["train"][i] for i in order], args.probe, args.crop)
        return

    args.out.mkdir(parents = True, exist_ok = True)
    train = make_dataset(paths["train"], seed = SEED, rc_prob = RC_PROB)
    val = make_dataset(paths["val"])
    constant_baseline(val)

    callbacks = [
        tf.keras.callbacks.CSVLogger(args.out / "history.csv"),
        KernelNorms(args.out / "norms.csv"), # before the swap, so it logs the trained weights, not the averaged ones
        # EMA: puts the averaged weights in the model for validation and at each epoch end, so ModelCheckpoint (and
        # EarlyStopping) below see and save them; must come before both. It swaps back at the next epoch begin.
        tf.keras.callbacks.SwapEMAWeights(swap_on_epoch = True),
        tf.keras.callbacks.ModelCheckpoint(args.out / "best.keras", monitor = "val_loss", save_best_only = True),
        tf.keras.callbacks.EarlyStopping(monitor = "val_loss", patience = PATIENCE),
    ]
    model.fit(
        train,
        validation_data = val,
        epochs = MAX_EPOCHS,
        callbacks = callbacks,
        verbose = 2, # what epoch we are at
        shuffle = False, # maintains shuffling order of data
    )

if __name__ == "__main__":
    main()
