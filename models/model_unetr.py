import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, Dense, Reshape, LayerNormalization,
    MultiHeadAttention, Add, UpSampling2D,
    BatchNormalization, Activation
)
from tensorflow.keras.models import Model


# ===============================
# METRICS
# ===============================
def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    intersection = tf.reduce_sum(y_true * y_pred)
    return (2. * intersection + smooth) / (
        tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth
    )


def iou_coef(y_true, y_pred, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection
    return (intersection + smooth) / (union + smooth)


# ===============================
# CNN BLOCK
# ===============================
def conv_block(x, filters):
    x = Conv2D(filters, 3, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    x = Conv2D(filters, 3, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    return x


# ===============================
# TRANSFORMER BLOCK
# ===============================
def transformer_block(x, embed_dim, num_heads):
    x1 = LayerNormalization()(x)
    attn = MultiHeadAttention(
        num_heads=num_heads,
        key_dim=embed_dim
    )(x1, x1)

    x2 = Add()([x, attn])

    x3 = LayerNormalization()(x2)
    mlp = Dense(embed_dim * 4, activation="relu")(x3)
    mlp = Dense(embed_dim)(mlp)

    return Add()([x2, mlp])


# ===============================
# UNETR MODEL
# ===============================
def build_unetr(
    input_shape=(128, 128, 3),
    patch_size=16,
    embed_dim=256,
    num_heads=8,
    num_layers=4
):
    inputs = Input(input_shape)

    # ---- Patch embedding ----
    x = Conv2D(
        embed_dim,
        kernel_size=patch_size,
        strides=patch_size,
        padding="valid"
    )(inputs)

    h = input_shape[0] // patch_size
    w = input_shape[1] // patch_size

    x = Reshape((h * w, embed_dim))(x)

    # ---- Transformer encoder ----
    for _ in range(num_layers):
        x = transformer_block(x, embed_dim, num_heads)

    # ---- Reshape to feature map ----
    x = Reshape((h, w, embed_dim))(x)

    # ---- Decoder ----
    x = UpSampling2D((2, 2))(x)
    x = conv_block(x, 256)

    x = UpSampling2D((2, 2))(x)
    x = conv_block(x, 128)

    x = UpSampling2D((2, 2))(x)
    x = conv_block(x, 64)

    x = UpSampling2D((2, 2))(x)
    x = conv_block(x, 32)

    outputs = Conv2D(1, 1, activation="sigmoid")(x)

    return Model(inputs, outputs, name="UNETR")