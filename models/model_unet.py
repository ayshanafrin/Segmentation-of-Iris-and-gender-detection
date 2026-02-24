import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, UpSampling2D,
    concatenate, Dropout, BatchNormalization, Activation
)
from tensorflow.keras.models import Model

# -------------------------------
# Metrics
# -------------------------------
def dice_coef(y_true, y_pred, smooth=1):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    return (2. * intersection + smooth) / (
        tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth
    )

def iou_coef(y_true, y_pred, smooth=1):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection
    return (intersection + smooth) / (union + smooth)

# -------------------------------
# Convolution Block
# -------------------------------
def conv_block(x, filters, dropout_rate):
    x = Conv2D(filters, (3,3), padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    x = Conv2D(filters, (3,3), padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    x = Dropout(dropout_rate)(x)
    return x

# -------------------------------
# U-Net Model
# -------------------------------
def build_unet(input_shape=(128,128,3)):
    inputs = Input(input_shape)

    # Encoder
    c1 = conv_block(inputs, 64, 0.1)
    p1 = MaxPooling2D()(c1)

    c2 = conv_block(p1, 128, 0.2)
    p2 = MaxPooling2D()(c2)

    c3 = conv_block(p2, 256, 0.3)
    p3 = MaxPooling2D()(c3)

    c4 = conv_block(p3, 512, 0.4)
    p4 = MaxPooling2D()(c4)

    # Bottleneck
    bn = conv_block(p4, 1024, 0.5)

    # Decoder
    u1 = UpSampling2D()(bn)
    u1 = concatenate([u1, c4])
    c5 = conv_block(u1, 512, 0.4)

    u2 = UpSampling2D()(c5)
    u2 = concatenate([u2, c3])
    c6 = conv_block(u2, 256, 0.3)

    u3 = UpSampling2D()(c6)
    u3 = concatenate([u3, c2])
    c7 = conv_block(u3, 128, 0.2)

    u4 = UpSampling2D()(c7)
    u4 = concatenate([u4, c1])
    c8 = conv_block(u4, 64, 0.1)

    outputs = Conv2D(1, (1,1), activation="sigmoid")(c8)

    model = Model(inputs, outputs)
    return model