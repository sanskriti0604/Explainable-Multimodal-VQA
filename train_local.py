import json
import torch
import os
import glob
from torch.utils.data import Dataset, DataLoader
from transformers import AutoProcessor, BlipForQuestionAnswering
from torch.optim import AdamW
from PIL import Image
from tqdm import tqdm
from peft import get_peft_model, LoraConfig
from torch.cuda.amp import autocast, GradScaler

BATCH_SIZE = 8
GRAD_ACCUMULATION = 4
NUM_WORKERS = 4
MAX_TEXT_LEN = 32
EPOCHS = 5
LEARNING_RATE = 1e-4

BASE_DIR = os.getcwd()
IMAGE_DIR = os.path.join(BASE_DIR, "images", "train2014")
PROCESSED_DATA_FILE = os.path.join(BASE_DIR, "vqa_processed.json")
OUTPUT_DIR = os.path.join(BASE_DIR, "neon_intelligence_model")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")

MODEL_NAME = "Salesforce/blip-vqa-base"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class VQADataset(Dataset):
    def __init__(self, data, processor, img_root):
        self.data = data
        self.processor = processor
        self.img_root = img_root

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        entry = self.data[idx]
        img_filename = os.path.basename(entry['image_path'])
        img_path = os.path.join(self.img_root, img_filename)

        try:
            image = Image.open(img_path).convert("RGB")
        except:
            return self.__getitem__((idx + 1) % len(self))

        enc = self.processor(
            images=image,
            text=entry['question'],
            padding="max_length",
            max_length=MAX_TEXT_LEN,
            truncation=True,
            return_tensors="pt"
        )
        lbl = self.processor(
            text=entry['answer'],
            padding="max_length",
            max_length=MAX_TEXT_LEN,
            truncation=True,
            return_tensors="pt"
        ).input_ids

        return {k: v.squeeze() for k, v in enc.items()} | {'labels': lbl.squeeze()}


def save_checkpoint(model, processor, epoch, loss):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    ckpt_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch_{epoch}")
    model.save_pretrained(ckpt_path)
    processor.save_pretrained(ckpt_path)

    latest_path = os.path.join(OUTPUT_DIR, "final_model")
    model.save_pretrained(latest_path)
    processor.save_pretrained(latest_path)
    print(f"✅ Checkpoint saved to: {ckpt_path}")


def train():
    print(f"🚀 Starting Local Training on {device}")
    print(f"⚙️  Config: Batch {BATCH_SIZE} | Accumulation {GRAD_ACCUMULATION} | Workers {NUM_WORKERS}")

    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = BlipForQuestionAnswering.from_pretrained(MODEL_NAME)

    peft_config = LoraConfig(
        inference_mode=False,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["query", "key", "value", "dense"],
        bias="none"
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    model = model.to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    scaler = torch.amp.GradScaler('cuda')

    print("📂 Loading Dataset...")
    if not os.path.exists(PROCESSED_DATA_FILE):
        print(f"❌ Error: {PROCESSED_DATA_FILE} not found. Run preprocessing.py first!")
        return

    with open(PROCESSED_DATA_FILE, 'r') as f:
        all_data = json.load(f)

    dataset = VQADataset(all_data, processor, IMAGE_DIR)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    print(f"✅ Loaded {len(dataset)} samples. Training started...")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        optimizer.zero_grad()

        loop = tqdm(loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")

        for i, batch in enumerate(loop):
            batch = {k: v.to(device) for k, v in batch.items()}

            with torch.amp.autocast('cuda'):
                outputs = model(**batch)
                loss = outputs.loss / GRAD_ACCUMULATION

            scaler.scale(loss).backward()

            if (i + 1) % GRAD_ACCUMULATION == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            current_loss = loss.item() * GRAD_ACCUMULATION
            total_loss += current_loss
            loop.set_postfix(loss=current_loss)

        avg_loss = total_loss / len(loader)
        print(f"📉 Epoch {epoch + 1} Avg Loss: {avg_loss:.4f}")
        save_checkpoint(model, processor, epoch, avg_loss)

    print("🎉 Training Complete! Model saved in 'neon_intelligence_model/final_model'")


if __name__ == "__main__":
    torch.multiprocessing.freeze_support()
    train()