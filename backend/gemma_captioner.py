import os
import sys
import argparse
import glob
import time

try:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

DEFAULT_PROMPT = (
    "Describe this image in one detailed paragraph for image-generation model training. "
    "Describe subject, pose, clothing, background, lighting, and art style in plain natural language. "
    "Do not mention that it is an image or add any meta commentary. Do not use markdown."
)


def run_mock_captioner(image_paths, trigger_word):
    print("Warning: Missing required packages (torch, transformers, Pillow). Running in mock mode.")
    total = len(image_paths)
    for i, path in enumerate(image_paths):
        base = os.path.splitext(path)[0]
        txt_path = base + ".txt"
        caption = "a detailed photo, dummy caption for testing"
        if trigger_word:
            caption = f"{trigger_word}, {caption}"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(caption)
        print(f"[TAGGER_PROGRESS] {i + 1}/{total}")
        time.sleep(0.3)
    print("Mock captioning complete.")


def run_real_captioner(image_paths, model_path, prompt, trigger_word):
    print(f"Loading Gemma captioner model from local folder: {model_path} ...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    # Loaded strictly from a local folder the user downloaded beforehand, so this never
    # touches Hugging Face's gated-model auth flow at runtime.
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        device_map="auto" if device == "cuda" else None,
        dtype=dtype,
        local_files_only=True,
    )
    if device == "cpu":
        model.to(device)
    model.eval()

    total = len(image_paths)
    for i, path in enumerate(image_paths):
        try:
            image = Image.open(path).convert("RGB")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device, dtype=dtype if device == "cuda" else None)

            with torch.inference_mode():
                output_ids = model.generate(**inputs, max_new_tokens=180, do_sample=False)

            input_len = inputs["input_ids"].shape[-1]
            caption = processor.decode(output_ids[0][input_len:], skip_special_tokens=True).strip()

            if trigger_word:
                caption = f"{trigger_word}, {caption}"

            base = os.path.splitext(path)[0]
            txt_path = base + ".txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(caption)

        except Exception as e:
            print(f"Error processing {path}: {e}")

        print(f"[TAGGER_PROGRESS] {i + 1}/{total}")

    if device == "cuda":
        del model
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data_dir", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True,
                         help="Local folder containing the pre-downloaded Gemma model (config.json etc.)")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument("--trigger_word", type=str, default="")
    args = parser.parse_args()

    image_paths = []
    seen = set()
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.webp"]:
        for p in glob.glob(os.path.join(args.train_data_dir, ext)):
            # Windows globbing is case-insensitive, so dedupe by normalized case
            key = os.path.normcase(os.path.normpath(p))
            if key not in seen:
                seen.add(key)
                image_paths.append(p)
    image_paths.sort()

    total = len(image_paths)
    if total == 0:
        print("No images found in the dataset folder.")
        return

    if not HAS_DEPS:
        print("Found {} images. Starting Gemma local captioning (mock mode)...".format(total))
        run_mock_captioner(image_paths, args.trigger_word)
        return

    if not os.path.isdir(args.model_path) or not os.path.exists(os.path.join(args.model_path, "config.json")):
        print(f"Error: '{args.model_path}' is not a valid local model folder (config.json not found).")
        print("Download the model beforehand, e.g.:")
        print(f"  huggingface-cli download google/gemma-4-E4B-it --local-dir \"{args.model_path}\"")
        print("(Requires accepting the license on huggingface.co and logging in once with `huggingface-cli login`.)")
        sys.exit(1)

    print(f"Found {total} images. Starting Gemma local captioning ({args.model_path})...")
    run_real_captioner(image_paths, args.model_path, args.prompt, args.trigger_word)


if __name__ == "__main__":
    main()
