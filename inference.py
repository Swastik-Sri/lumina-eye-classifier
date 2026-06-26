import argparse
import json
import torch
from torchvision import transforms
from PIL import Image


def load_model(model_path, config_path):
    with open(config_path) as f:
        config = json.load(f)

    model = torch.jit.load(model_path, map_location="cpu")
    model.eval()
    return model, config


def build_transform(img_size):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])


def predict(image_path, model, config):
    transform    = build_transform(config["img_size"])
    img          = Image.open(image_path).convert("RGB")
    tensor       = transform(img).unsqueeze(0)
    threshold    = config["threshold"]

    with torch.no_grad():
        probs        = torch.softmax(model(tensor), dim=1)[0]
        disease_prob = probs[1].item()
        label        = 1 if disease_prob >= threshold else 0

    result = {
        "label"           : config["classes"][str(label)],
        "disease_prob"    : round(disease_prob * 100, 2),
        "normal_prob"     : round(probs[0].item() * 100, 2),
        "threshold_used"  : threshold,
        "flagged_positive": bool(label),
    }
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Lumina Eye Disease Classifier — inference"
    )
    parser.add_argument(
        "--image",  required=True,
        help="Path to fundus image"
    )
    parser.add_argument(
        "--model",  default="lumina_eye_classifier.pt",
        help="Path to TorchScript model"
    )
    parser.add_argument(
        "--config", default="model_config.json",
        help="Path to model config JSON"
    )
    args = parser.parse_args()

    model, config = load_model(args.model, args.config)
    result        = predict(args.image, model, config)

    print(f"\nImage   : {args.image}")
    print(f"Result  : {result['label']}")
    print(f"Disease : {result['disease_prob']:.1f}%")
    print(f"Normal  : {result['normal_prob']:.1f}%")
    print(f"Threshold: {result['threshold_used']}")

    if result["flagged_positive"]:
        print("\nRecommendation: Refer to ophthalmologist for clinical review.")
    else:
        print("\nRecommendation: No indicators detected. Routine follow-up.")


if __name__ == "__main__":
    main()
