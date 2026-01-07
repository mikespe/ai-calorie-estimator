"""Fine-tune Qwen2-VL on Nutrition5k dataset for calorie estimation."""
import json
import os
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info


# Instruction template
INSTRUCTION = """You are a calorie estimation expert. Analyze the food in this image and estimate the total calories.

Consider portion sizes, food types, and cooking methods. Respond with ONLY a single integer number representing the estimated calories."""


class CalorieDataset(Dataset):
    """Dataset for calorie estimation from Nutrition5k labels."""

    def __init__(self, labels_path: str, data_dir: str, processor):
        with open(labels_path, 'r') as f:
            data = json.load(f)

        self.samples = []
        self.processor = processor
        self.data_dir = data_dir

        for item in data.get("meals", []):
            image_path = os.path.join(data_dir, item['image'])
            if os.path.exists(image_path):
                self.samples.append({
                    'image_path': image_path,
                    'calories': item['calories'],
                })
            else:
                print(f"Warning: Image not found: {image_path}")

        print(f"Loaded {len(self.samples)} training examples")
        cals = [s['calories'] for s in self.samples]
        print(f"Calorie range: {min(cals)} - {max(cals)}")
        print(f"Average calories: {sum(cals) / len(cals):.0f}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample['image_path']).convert('RGB')
        return {'image': image, 'calories': sample['calories']}


def format_sample_for_training(sample, processor):
    """Format a sample for Qwen2-VL training."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": sample["image"]},
                {"type": "text", "text": INSTRUCTION}
            ]
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": str(sample["calories"])}]
        },
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    )

    inputs["labels"] = inputs["input_ids"].clone()
    return inputs


class QwenVLDataCollator:
    """Data collator for vision-language training."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):
        batch_inputs = [format_sample_for_training(feat, self.processor) for feat in features]

        batch = {}
        for key in batch_inputs[0].keys():
            batch[key] = torch.cat([b[key] for b in batch_inputs], dim=0)

        return batch


def main():
    print("="*60)
    print("CALORIE ESTIMATOR - FINE-TUNING QWEN2-VL")
    print("="*60)

    # 1. Load model with 4-bit quantization
    print("\n[1/6] Loading Qwen2-VL-2B-Instruct with 4-bit quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct",
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")
    print(f"[OK] Model loaded on {model.device}")

    # 2. Add LoRA adapters
    print("\n[2/6] Adding LoRA adapters...")
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 3. Load dataset
    print("\n[3/6] Loading Nutrition5k dataset...")
    dataset = CalorieDataset("./data/labels.json", "./data", processor)

    # 4. Test before training
    print("\n[4/6] Testing model BEFORE fine-tuning (3 samples)...")
    model.eval()
    for i in range(min(3, len(dataset))):
        sample = dataset[i]
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": sample["image"]},
                {"type": "text", "text": INSTRUCTION}
            ]
        }]

        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to(model.device)

        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=50, temperature=0.3)

        generated_ids = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, output_ids)]
        prediction = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        print(f"  Sample {i+1}: True={sample['calories']}, Predicted={prediction}")

    # 5. Train
    print("\n[5/6] Starting training...")
    print("This will take approximately 20-40 minutes on RTX 4060")
    print("-" * 60)

    training_args = TrainingArguments(
        output_dir="./models/calorie-estimator-checkpoints",
        num_train_epochs=5,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
        fp16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=QwenVLDataCollator(processor),
    )

    trainer_stats = trainer.train()

    print("\n" + "="*60)
    print("Training completed!")
    print(f"Training time: {trainer_stats.metrics['train_runtime']:.2f} seconds")
    print(f"Training loss: {trainer_stats.metrics['train_loss']:.4f}")
    print("="*60)

    # 6. Save model
    print("\n[6/6] Saving fine-tuned model...")
    output_dir = "./models/calorie-estimator-lora"
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)

    print(f"\n[OK] Model saved to: {output_dir}")
    print("\nNext steps:")
    print("1. Update config.py MODEL_ID to './models/calorie-estimator-lora'")
    print("2. Restart your API server")
    print("="*60)


if __name__ == "__main__":
    main()
