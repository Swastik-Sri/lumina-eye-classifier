import json
import torch
import gradio as gr
from torchvision import transforms
from PIL import Image


with open("model_config.json") as f:
    config = json.load(f)

THRESHOLD = config["threshold"]
IMG_SIZE  = config["img_size"]
METRICS   = config["metrics"]

model = torch.jit.load("lumina_eye_classifier.pt", map_location="cpu")
model.eval()

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def predict(image):
    if image is None:
        return None, "No image provided."

    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        probs        = torch.softmax(model(tensor), dim=1)[0]
        disease_prob = probs[1].item()
        normal_prob  = probs[0].item()
        label        = 1 if disease_prob >= THRESHOLD else 0

    scores = {
        "Normal"      : round(normal_prob,  4),
        "Eye Disease" : round(disease_prob, 4),
    }

    verdict = (
        "Possible eye disease detected. Please consult an ophthalmologist."
        if label == 1
        else "No disease indicators found."
    )

    details = (
        f"{verdict}\n\n"
        f"Disease probability : {disease_prob * 100:.1f}%\n"
        f"Normal  probability : {normal_prob  * 100:.1f}%\n"
        f"Decision threshold  : {THRESHOLD}\n\n"
        f"This tool is for research and screening purposes only.\n"
        f"Always confirm findings with a licensed ophthalmologist."
    )

    return scores, details


with gr.Blocks(theme=gr.themes.Soft(), title="Lumina Eye Classifier") as demo:

    gr.Markdown("""
    # Lumina Eye Disease Classifier
    **Ocular disease screening from fundus images**

    Detects cataract, glaucoma, and diabetic retinopathy using a
    MobileNetV3-Small model exported to TorchScript for edge deployment.
    """)

    gr.Markdown(f"""
    | Accuracy | Recall | Precision | F1 |
    |----------|--------|-----------|-----|
    | {METRICS['accuracy']:.1f}% | {METRICS['recall']:.1f}% | {METRICS['precision']:.1f}% | {METRICS['f1']:.1f}% |

    *Threshold optimised for recall — minimises missed disease cases.*
    """)

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="Upload Fundus Image")
            submit_btn  = gr.Button("Analyse", variant="primary")

        with gr.Column(scale=1):
            label_out  = gr.Label(num_top_classes=2, label="Prediction")
            detail_out = gr.Textbox(label="Details", lines=9)

    submit_btn.click(
        fn      = predict,
        inputs  = [image_input],
        outputs = [label_out, detail_out],
    )

    gr.Markdown("""
    ---
    **Medical Disclaimer:** This is a research prototype and is NOT a
    certified medical device. Do not use for clinical diagnosis.
    Always consult a qualified ophthalmologist for eye health concerns.

    **Input requirements:** Fundus (retinal) camera images only.
    Standard phone photographs will not produce valid results.
    """)


demo.launch()
