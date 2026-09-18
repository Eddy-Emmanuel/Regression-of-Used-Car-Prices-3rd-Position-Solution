"""
A small embeddings-based neural net: each categorical column gets its own
embedding (sized from `label_encoding`'s `CAT_SIZE`/`CAT_EMB`), numerical
columns feed in directly, and the two branches are concatenated into a
plain MLP regression head.
"""
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Model


def build_model(cat_cols, num_cols, cat_size, cat_emb):
    """Build the categorical-embeddings + numerical MLP regressor.

    Parameters
    ----------
    cat_cols, num_cols
        Column name lists (only their lengths/order matter here).
    cat_size, cat_emb
        Per-categorical-column vocabulary size and embedding dimension,
        as returned by `src.feature_engineering.label_encoding`.
    """
    # Categorical branch
    x_input_cats = Input(shape=(len(cat_cols),))
    embs = []
    for j in range(len(cat_cols)):
        e = tf.keras.layers.Embedding(cat_size[j], cat_emb[j])
        x = e(x_input_cats[:, j])
        x = tf.keras.layers.Flatten()(x)
        embs.append(x)

    # Numerical branch
    x_input_nums = Input(shape=(len(num_cols),))

    # Combine
    concatenated = tf.keras.layers.Concatenate(axis=-1)(embs + [x_input_nums])
    x = Dense(256, activation="gelu")(concatenated)
    x = Dense(256, activation="relu")(x)
    x = Dense(256, activation="relu")(x)
    x = Dense(1, activation="linear")(x)

    return Model(inputs=[x_input_cats, x_input_nums], outputs=x)


def get_lr_schedule(epochs: int = 3):
    """Piecewise learning-rate schedule: 0.001 for the first 2 epochs then
    0.0001 afterwards (matches the notebook's 3-epoch default)."""
    lrs = [0.001] * 2 + [0.0001] * max(epochs - 2, 1)

    def lrfn(epoch):
        return lrs[min(epoch, len(lrs) - 1)]

    return lrfn


def plot_lr_schedule(epochs: int = 3):
    lrfn = get_lr_schedule(epochs)
    rng = list(range(epochs))
    lr_y = [lrfn(x) for x in rng]
    plt.figure(figsize=(10, 4))
    plt.plot(rng, lr_y, "-o")
    print(
        "Learning rate schedule: {:.3g} to {:.3g} to {:.3g}".format(
            lr_y[0], max(lr_y), lr_y[-1]
        )
    )
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate Schedule")
    plt.show()


def get_lr_callback(epochs: int = 3):
    lrfn = get_lr_schedule(epochs)
    return tf.keras.callbacks.LearningRateScheduler(lrfn, verbose=True)
