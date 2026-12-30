"""
CRNN (Convolutional Recurrent Neural Network) model architecture for sequence OCR.
Incorporates a custom OCRModel subclass for training with CTC Loss.

- Input: 64 px high line image, 512 px wide by default (any multiple of 4)
- 6 CNN blocks, horizontal stride 4 -> width/4 output timesteps (128 at 512 px)
- Recurrent head per script (RNN_HEADS): Jawa and Bali Dense 512 + 2x BiLSTM(256), Sunda Dense 256 + 1x BiLSTM(128)
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

RNN_HEADS = {
    "jawa": {"dense": 512, "lstm": 256, "lstm_layers": 2, "lstm_dropout": True},
    "bali": {"dense": 512, "lstm": 256, "lstm_layers": 2, "lstm_dropout": True},
    "sunda": {"dense": 256, "lstm": 128, "lstm_layers": 1, "lstm_dropout": False},
}


def ctc_loss(labels: tf.Tensor, label_length: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
    """Per-sample CTC loss; the blank is the last class.

    Labels go in as a SparseTensor on purpose: with dense labels tf.nn.ctc_loss runs a
    Python-built scan over all time steps (1350 ms per batch of 32 on CPU), with sparse labels
    it uses the native op / cuDNN (9 ms) and returns the same loss and gradient.
    """
    lengths = tf.reshape(tf.cast(label_length, tf.int32), [-1])
    logits = tf.cast(logits, tf.float32)
    # The native op refuses a line without labels (text in another script: read nothing). Its loss is that of
    # the only path left, blank at every step; the op gets one made-up label for it and that result is dropped.
    empty = tf.equal(lengths, 0)
    sparse = tf.RaggedTensor.from_tensor(tf.cast(labels, tf.int32), lengths=tf.maximum(lengths, 1)).to_sparse()
    shape = tf.shape(logits)
    loss = tf.nn.ctc_loss(
        labels=tf.cast(sparse, tf.int32),
        logits=logits,
        label_length=None,
        logit_length=tf.fill([shape[0]], shape[1]),
        logits_time_major=False,
        blank_index=int(logits.shape[2]) - 1,
    )
    nothing = -tf.reduce_sum(tf.nn.log_softmax(logits)[:, :, -1], axis=1)
    return tf.where(empty, nothing, loss)


class OCRModel(keras.Model):
    """Custom Keras Model that handles CTC Loss calculation and gradient updates."""
    def __init__(self, base_model: keras.Model, **kwargs):
        super().__init__(**kwargs)
        self.base_model = base_model
        self.loss_tracker = keras.metrics.Mean(name="loss")

    def call(self, inputs):
        # Standard forward pass
        return self.base_model(inputs)

    def train_step(self, data):
        # data is a tuple of (inputs, dummy_targets)
        # inputs is a dict of {"image": img, "label": lbl, "label_length": len}
        inputs, _ = data
        images = inputs["image"]
        labels = inputs["label"]
        label_length = inputs["label_length"]

        with tf.GradientTape() as tape:
            # 1. Forward pass to get logits [batch_size, time_steps, num_classes + 1]
            logits = self(images, training=True)

            # 2. CTC loss (float32 even under mixed precision: the logits layer is float32)
            mean_loss = tf.reduce_mean(ctc_loss(labels, label_length, logits))
            # with mixed precision the optimizer is a LossScaleOptimizer: scale up so fp16
            # gradients do not underflow; apply_gradients scales them back (no-op in float32)
            scaled_loss = self.optimizer.scale_loss(mean_loss)

        # 3. Compute gradients and apply
        grads = tape.gradient(scaled_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))

        # 4. Update and return loss metric
        self.loss_tracker.update_state(mean_loss)
        return {"loss": self.loss_tracker.result()}

    def test_step(self, data):
        inputs, _ = data
        images = inputs["image"]
        labels = inputs["label"]
        label_length = inputs["label_length"]

        # Forward pass
        logits = self(images, training=False)

        mean_loss = tf.reduce_mean(ctc_loss(labels, label_length, logits))

        self.loss_tracker.update_state(mean_loss)
        return {"loss": self.loss_tracker.result()}

    @property
    def metrics(self):
        return [self.loss_tracker]

def create_model(
    num_classes: int,
    img_width: int = 512,
    img_height: int = 64,
    script: str = "jawa",
) -> tuple[keras.Model, keras.Model, keras.Model]:
    """Build and return the training, inference, and base CRNN models.

    Parameters
    ----------
    num_classes : int
        Number of characters in vocabulary.
    img_width : int
        Width of input line images (default 512).
    img_height : int
        Height of input line images (default 64).
    script : str
        selects the recurrent head (RNN_HEADS).

    Returns
    -------
    tuple[keras.Model, keras.Model, keras.Model]
        (training_model, inference_model, base_model)
    """
    # ── Base CRNN Model (Dynamic Batch) ────────────────────────────────
    base_input = layers.Input(shape=(img_height, img_width, 1), name="base_image", dtype="float32")

    # CNN Block 1: Conv 32 (3,3) + BN + ReLU + MaxPool (2,2)
    # Input: [batch, 64, 512, 1] -> Output: [batch, 32, 256, 32]
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="conv1")(base_input)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.ReLU(name="relu1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)

    # CNN Block 2: Conv 64 (3,3) + BN + ReLU + MaxPool (2,2)
    # Input: [batch, 32, 256, 32] -> Output: [batch, 16, 128, 64]
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.ReLU(name="relu2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)

    # CNN Block 3: Conv 128 (3,3) + BN + ReLU + MaxPool (2,1)
    # Input: [batch, 16, 128, 64] -> Output: [batch, 8, 128, 128]
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.ReLU(name="relu3")(x)
    x = layers.MaxPooling2D((2, 1), name="pool3")(x)

    # CNN Block 4: Conv 128 (3,3) + BN + ReLU + MaxPool (2,1)
    # Input: [batch, 8, 128, 128] -> Output: [batch, 4, 128, 128]
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv4")(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.ReLU(name="relu4")(x)
    x = layers.MaxPooling2D((2, 1), name="pool4")(x)

    # CNN Block 5: Conv 256 (3,3) + BN + ReLU + MaxPool (2,1)
    # Input: [batch, 4, 128, 128] -> Output: [batch, 2, 128, 256]
    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False, name="conv5")(x)
    x = layers.BatchNormalization(name="bn5")(x)
    x = layers.ReLU(name="relu5")(x)
    x = layers.MaxPooling2D((2, 1), name="pool5")(x)

    # CNN Block 6: Conv 256 (3,3) + BN + ReLU + MaxPool (2,1)
    # Input: [batch, 2, 128, 256] -> Output: [batch, 1, 128, 256]
    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False, name="conv6")(x)
    x = layers.BatchNormalization(name="bn6")(x)
    x = layers.ReLU(name="relu6")(x)
    x = layers.MaxPooling2D((2, 1), name="pool6")(x)

    if img_height % 64 != 0 or img_width % 4 != 0:
        raise ValueError("CRNN expects img_height divisible by 64 and img_width divisible by 4")

    time_steps = img_width // 4
    feature_dim = (img_height // 64) * 256

    # Reshape CNN features to a left-to-right sequence.
    x = layers.Permute((2, 1, 3), name="permute")(x)
    x = layers.Reshape(target_shape=(time_steps, feature_dim), name="reshape")(x)

    # Recurrent head. The two scripts were tuned apart and their weights are not interchangeable:
    # Jawa (91 classes, long pasangan stacks) Dense 512 + 2x BiLSTM(256) with dropout,
    # Sunda (69 classes) Dense 256 + 1x BiLSTM(128).
    head = RNN_HEADS[script]
    x = layers.Dense(head["dense"], name="dense1")(x)
    x = layers.BatchNormalization(name="bn_dense1")(x)
    x = layers.ReLU(name="relu_dense1")(x)
    x = layers.Dropout(0.3, name="dropout1")(x)

    for i in range(1, head["lstm_layers"] + 1):
        if head["lstm_dropout"]:
            x = layers.Bidirectional(
                layers.LSTM(head["lstm"], return_sequences=True, dropout=0.1, recurrent_dropout=0.0),
                name=f"lstm{i}"
            )(x)
            x = layers.Dropout(0.2, name=f"dropout_lstm{i}")(x)
        else:
            x = layers.Bidirectional(layers.LSTM(head["lstm"], return_sequences=True), name=f"lstm{i}")(x)

    # Output logits (activation=None)
    y_pred = layers.Dense(num_classes + 1, activation=None, name="dense2", dtype="float32")(x)

    base_model = keras.Model(inputs=base_input, outputs=y_pred, name="crnn_base")

    # ── Training Model (Subclassed OCRModel) ──────────────────────────
    training_model = OCRModel(base_model=base_model, name="ocr_training")

    # ── Inference Model (Fixed batch size of 1 for TFLite compilation) ──
    inference_img = layers.Input(batch_shape=(1, img_height, img_width, 1), name="image", dtype="float32")
    inference_logits = base_model(inference_img)
    # Apply softmax only here for inference decoding!
    inference_preds = layers.Softmax(name="softmax")(inference_logits)

    inference_model = keras.Model(inputs=inference_img, outputs=inference_preds, name="crnn_inference")

    return training_model, inference_model, base_model

def ctc_decode(predictions, max_length: int = 96) -> list[list[int]]:
    """Greedy decode predictions using TensorFlow's CTC decoder.

    Parameters
    ----------
    predictions : np.ndarray
        Softmax matrix from model prediction, shape [Batch, TimeSteps, NumClasses+1]
    max_length : int
        Maximum sequence length allowed.

    Returns
    -------
    list[list[int]]
        List of decoded integer label sequences.
    """
    input_len = tf.cast(tf.shape(predictions)[1], dtype="int32")
    batch_len = tf.cast(tf.shape(predictions)[0], dtype="int32")

    input_length = input_len * tf.ones(shape=(batch_len,), dtype="int32")

    # Use greedy decoder
    decoded, _ = tf.nn.ctc_greedy_decoder(
        inputs=tf.transpose(predictions, perm=[1, 0, 2]),
        sequence_length=input_length,
        merge_repeated=True
    )

    # Extract sparse tensor values
    sparse_decoded = decoded[0]
    dense_decoded = tf.sparse.to_dense(sparse_decoded, default_value=-1).numpy()

    results = []
    for seq in dense_decoded:
        # Filter out padding (-1)
        results.append([int(char_idx) for char_idx in seq if char_idx != -1])
    return results
