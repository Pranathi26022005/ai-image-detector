import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import cv2

# Load trained model
model = tf.keras.models.load_model("ai_detector_model.h5")

st.title("AI vs Real Image Detector with Explainability")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])


# -------- Proper Grad-CAM --------
def make_gradcam_heatmap(img_array, model, last_conv_layer_name="Conv_1"):
    # Get base model (MobileNetV2)
    base_model = model.layers[1]

    last_conv_layer = base_model.get_layer(last_conv_layer_name)

    # Create model that maps input -> last conv output
    last_conv_model = tf.keras.Model(
        base_model.input, last_conv_layer.output
    )

    # Create model that maps conv output -> final prediction
    classifier_input = tf.keras.Input(shape=last_conv_layer.output.shape[1:])
    x = classifier_input
    x = model.layers[2](x)
    classifier_output = model.layers[3](x)
    classifier_model = tf.keras.Model(classifier_input, classifier_output)

    with tf.GradientTape() as tape:
        conv_output = last_conv_model(img_array)
        tape.watch(conv_output)
        preds = classifier_model(conv_output)
        loss = preds[:, 0]

    grads = tape.gradient(loss, conv_output)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.reduce_max(heatmap)
    return heatmap.numpy()


# -------- Prediction Section --------
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image_resized = image.resize((224, 224))

    img_array = np.array(image_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        result = "Real Image"
        confidence = prediction * 100
    else:
        result = "AI Generated Image"
        confidence = (1 - prediction) * 100

    # -------- Layout Columns --------
    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded Image")

    with col2:
        st.subheader("Prediction:")

        if result == "Real Image":
            st.success(result)
        else:
            st.error(result)

        st.write(f"Confidence: {confidence:.2f}%")
        st.progress(int(confidence))

    # -------- Theoretical Explanation --------
    if prediction > 0.5:
        explanation = """
        The model detected texture variations, natural lighting differences,
        and irregular pixel patterns typical of real camera images.
        """
    else:
        explanation = """
        The model detected smooth textures, uniform lighting,
        and artificial edge consistency typical of AI-generated images.
        """

    st.subheader("Why this prediction?")
    st.write(explanation)

    # -------- Grad-CAM --------
    heatmap = make_gradcam_heatmap(img_array, model)

    heatmap = cv2.resize(heatmap, (224, 224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    superimposed_img = cv2.addWeighted(
        np.array(image_resized), 0.6, heatmap, 0.4, 0
    )

    st.subheader("Model Focus (Grad-CAM):")
    st.image(superimposed_img)