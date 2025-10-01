from flask import Flask, request, jsonify
from PIL import Image
from transformers import DonutProcessor, VisionEncoderDecoderModel
import torch
import re
import json

app = Flask(__name__)

MODEL_NAME = "naver-clova-ix/donut-base-finetuned-docvqa" 

print(f"Loading Donut model: {MODEL_NAME}...")
processor = DonutProcessor.from_pretrained(MODEL_NAME)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
print("Model loaded successfully.")

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def run_query(image, question):
    """Sends a single question to the Donut model and gets an answer."""
    pixel_values = processor(image, return_tensors="pt").pixel_values
    task_prompt = f"<s_docvqa><s_question>{question}</s_question><s_answer>"
    decoder_input_ids = processor.tokenizer(task_prompt, add_special_tokens=False, return_tensors="pt").input_ids

    outputs = model.generate(
        pixel_values.to(device),
        decoder_input_ids=decoder_input_ids.to(device),
        max_length=model.decoder.config.max_position_embeddings,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
        use_cache=True,
        bad_words_ids=[[processor.tokenizer.unk_token_id]],
        return_dict_in_generate=True,
    )

    sequence = processor.batch_decode(outputs.sequences)[0]
    sequence = sequence.replace(processor.tokenizer.eos_token, "").replace(processor.tokenizer.pad_token, "")
    
    cleaned_answer = re.sub(r"<s_docvqa><s_question>.*?</s_question><s_answer>", "", sequence).strip()
    
    # Clean the trailing tag from the output
    cleaned_answer = cleaned_answer.replace("</s_answer>", "").strip()
    return cleaned_answer

def normalize_amount(s):
    """Extracts a float from a string, removing currency symbols and commas."""
    if not s: return None
    cleaned = re.sub(r'[^\d.]', '', s)
    try:
        return float(cleaned)
    except (ValueError, TypeError):
        return None

@app.route("/extract", methods=["POST"])
def extract():
    if "file" not in request.files:
        return jsonify({"error": "file missing"}), 400
    
    file = request.files["file"]
    try:
        img = Image.open(file.stream).convert("RGB")
        
        # --- THE FINAL FIX: A hyper-specific question for the merchant ---
        questions = {
            "merchant": "What is the merchant name?",
            "amount": "What is the total amount?",
            "date": "What is the invoice date?",
            "category": "What category you'll provide for it?",
        }
        
        results = {}
        for key, question in questions.items():
            answer = run_query(img.copy(), question)
            print(f"Question: '{question}' -> Raw Answer: '{answer}'")
            results[key] = answer

        final_amount = normalize_amount(results.get("amount"))
        
        response = {
            "merchant": results.get("merchant") or "Unknown",
            "amount": final_amount,
            "date": results.get("date") or None,
            "full_extract": results
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        print(f"An error occurred: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

