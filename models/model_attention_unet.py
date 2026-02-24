import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, UpSampling2D,
    Concatenate, Activation, Multiply, BatchNormalization
)
from tensorflow.keras.models import Model


# =========================================================
# Metrics
# =========================================================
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


# =========================================================
# Basic Convolution Block
# =========================================================
def conv_block(x, filters):
    x = Conv2D(filters, 3, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    x = Conv2D(filters, 3, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    return x


# =========================================================
# Attention Gate
# =========================================================
def attention_gate(skip, gating, filters):
    """
    skip   : encoder feature map
    gating : decoder feature map
    """

    theta_x = Conv2D(filters, 1, padding="same")(skip)
    phi_g   = Conv2D(filters, 1, padding="same")(gating)

    add = tf.keras.layers.Add()([theta_x, phi_g])
    relu = Activation("relu")(add)

    psi = Conv2D(1, 1, padding="same")(relu)
    psi = Activation("sigmoid")(psi)

    out = Multiply()([skip, psi])
    return out


# =========================================================
# Attention U-Net
# =========================================================
def build_attention_unet(input_shape=(128, 128, 3)):
    inputs = Input(input_shape)

    # -------- Encoder --------
    c1 = conv_block(inputs, 64)
    p1 = MaxPooling2D((2, 2))(c1)

    c2 = conv_block(p1, 128)
    p2 = MaxPooling2D((2, 2))(c2)

    c3 = conv_block(p2, 256)
    p3 = MaxPooling2D((2, 2))(c3)

    c4 = conv_block(p3, 512)
    p4 = MaxPooling2D((2, 2))(c4)

    # -------- Bottleneck --------
    c5 = conv_block(p4, 1024)

    # -------- Decoder + Attention --------
    u6 = UpSampling2D((2, 2))(c5)
    a4 = attention_gate(c4, u6, 512)
    u6 = Concatenate()([u6, a4])
    c6 = conv_block(u6, 512)

    u7 = UpSampling2D((2, 2))(c6)
    a3 = attention_gate(c3, u7, 256)
    u7 = Concatenate()([u7, a3])
    c7 = conv_block(u7, 256)

    u8 = UpSampling2D((2, 2))(c7)
    a2 = attention_gate(c2, u8, 128)
    u8 = Concatenate()([u8, a2])
    c8 = conv_block(u8, 128)

    u9 = UpSampling2D((2, 2))(c8)
    a1 = attention_gate(c1, u9, 64)
    u9 = Concatenate()([u9, a1])
    c9 = conv_block(u9, 64)

    outputs = Conv2D(1, 1, activation="sigmoid")(c9)

    model = Model(inputs, outputs, name="Attention_UNet")
    return model