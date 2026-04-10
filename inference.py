import os
import argparse
import torch
import warnings
import re
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor
from qwen_vl_utils import process_vision_info

warnings.filterwarnings("ignore")
torch.backends.cuda.matmul.allow_tf32 = True

def natural_key(string_):
    """Sort filenames naturally"""
    return [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', string_)]

def resize_image_safe(img_path, max_size=2048):
    """Resize image to prevent OOM errors"""
    try:
        img = Image.open(img_path).convert("RGB")
        if max(img.size) > max_size:
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        return img
    except Exception as e:
        print(f"Error loading {img_path}: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="RedArch-VLM Inference Script with Hallucination Suppression")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the RedArch-VLM model weights")
    parser.add_argument("--image_folder", type=str, required=True, help="Directory containing historical archive images")
    parser.add_argument("--output_file", type=str, default="RedArch_results.txt", help="Output file path")
    args = parser.parse_args()

    if not os.path.exists(args.image_folder):
        print(f"Error: Folder {args.image_folder} not found.")
        return

    # Load all images
    all_files = [f for f in os.listdir(args.image_folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    all_files = sorted(all_files, key=natural_key)
    print(f"Found {len(all_files)} images for inference.")

    print("Loading Processor...")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    
    # =====================================================================
    # [RedArch-VLM Core Innovation] Strategy 2: Isolate Placeholder Contamination
    # Force padding_side to 'left' to physically prevent causal attention 
    # from being polluted by right-side padding tokens during generation.
    # =====================================================================
    processor.tokenizer.padding_side = 'left'

    print("Loading Model...")
    model = AutoModelForVision2Seq.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa"  
    )
    model.eval()

    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    terminators = [processor.tokenizer.eos_token_id, processor.tokenizer.pad_token_id]

    print(f"🚀 Starting inference...")
    
    # =====================================================================
    # [RedArch-VLM Core Innovation] Strategy 2 (Cont.): Enforce Batch Size = 1
    # Strict single-sample inference eliminates internal alignment padding.
    # =====================================================================
    BATCH_SIZE = 1 

    for i in range(0, len(all_files), BATCH_SIZE):
        batch_files = all_files[i : i + BATCH_SIZE]
        imgs = [resize_image_safe(os.path.join(args.image_folder, f)) for f in batch_files]
        valid_imgs = [img for img in imgs if img is not None]
        
        if not valid_imgs:
            continue

        # =====================================================================
        # [RedArch-VLM Core Innovation] Strategy 3: Negative Prompt Constraint
        # Stripping the "assistant persona" to truncate the probability space 
        # of redundant textual explanations and hallucinated content.
        # =====================================================================
        batch_msgs = [
            [{"role": "user", "content": [
                {"type": "image", "image": img}, 
                {"type": "text", "text": "提取图片中的所有文字。不解释，不加标点，不编造。"}
            ]}]
            for img in valid_imgs
        ]

        text_prompts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_msgs]
        image_inputs, video_inputs = process_vision_info(batch_msgs)
        
        inputs = processor(
            text=text_prompts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to("cuda")

        with torch.no_grad():
            # =====================================================================
            # [RedArch-VLM Core Innovation] Strategy 1: Remove Repetition Penalty
            # Do NOT use `repetition_penalty` or `no_repeat_ngram_size`. 
            # This restores the unbiased Softmax mapping for naturally repeating 
            # characters in historical documents.
            # =====================================================================
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=1536,
                do_sample=False,        
                eos_token_id=terminators,
                pad_token_id=processor.tokenizer.pad_token_id,
            )

        generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        output_texts = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        
        with open(args.output_file, 'a', encoding='utf-8') as f:
            for res in output_texts:
                clean_res = res.replace('\n', '').replace('\r', '').strip()
                clean_res = clean_res.replace('///', '/')
                f.write(f"{clean_res}///")

        print(f"Processed image {i+1}/{len(all_files)}: {batch_files[0]}")

    print(f"✅ Inference complete. Results saved to {args.output_file}")

if __name__ == "__main__":
    main()