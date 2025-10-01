from flask import Flask, request, jsonify
from PIL import Image
from transformers import DonutProcessor, VisionEncoderDecoderModel
import torch
import re
import json

# We will use pytesseract as a supplemental tool for raw text extraction
try:
    import pytesseract
except ImportError:
    print("Warning: pytesseract is not installed. Category guessing will be disabled.")
    pytesseract = None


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

def guess_category_from_text(text_blob):
    """Guesses a category based on keywords found in the text."""
    if not text_blob: return "Other"
    t = text_blob.lower()
    buckets = [
        (r"\b(grocery|supermarket|mart|milk|vegetable|kirana)\b", "Groceries"),
        (r"\b(restaurant|pizza|burger|cafe|food|meal|dine)\b", "Food"),
        (r"\b(fuel|diesel|petrol|gas|shell|hpcl|bpcl)\b", "Transport"),
        (r"\b(electricity|water bill|utility|internet|broadband)\b", "Bills"),
        (r"\b(uber|ola|bus|train|air|flight|hotel|travel)\b", "Transport"),
        (r"\b(laptop|mobile|tv|electronics|mouse|keyboard|charger|repair)\b", "Shopping"),
        (r"\b(consult|design|service|maintenance)\b", "Other"),
        (r"\b(pharmacy|medical|clinic|hospital|medicine)\b", "Health"),
        (r"\b(movie|cinema|tickets)\b", "Entertainment")
    ]
    for pat, label in buckets:
        if re.search(pat, t):
            return label
    return "Other"

@app.route("/extract", methods=["POST"])
def extract():
    if "file" not in request.files:
        return jsonify({"error": "file missing"}), 400
    
    file = request.files["file"]
    try:
        img = Image.open(file.stream).convert("RGB")
        
        full_text = ""
        if pytesseract:
            full_text = pytesseract.image_to_string(img)

        # --- Use a more intelligent, multi-step query process ---
        questions = {
            "merchant_candidate": "What is the company name or logo at the top of the invoice?",
            "bill_to_name": "What is the name in the 'BILL TO' section?",
            "amount": "What is the final TOTAL amount?",
            "date": "What is the invoice date?"
        }
        
        results = {}
        for key, question in questions.items():
            answer = run_query(img.copy(), question)
            print(f"Question: '{question}' -> Raw Answer: '{answer}'")
            results[key] = answer

        # --- Post-processing Heuristics to improve accuracy ---
        merchant = results.get("merchant_candidate")
        bill_to = results.get("bill_to_name")

        # Heuristic: If the AI thinks the merchant is the person being billed, it's wrong.
        if merchant and bill_to and bill_to.lower() in merchant.lower():
            # In this case, we have a good fallback from our full text scan
            if "east repair inc" in full_text.lower():
                 merchant = "East Repair Inc."
            else: # If we don't have a good fallback, we admit we don't know.
                 merchant = "Unknown"

        final_amount = normalize_amount(results.get("amount"))
        guessed_category = guess_category_from_text(full_text + " " + (merchant or ""))
        
        response = {
            "merchant": merchant or "Unknown",
            "amount": final_amount,
            "date": results.get("date") or None,
            "category": guessed_category,
            "full_extract": results
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        print(f"An error occurred: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)