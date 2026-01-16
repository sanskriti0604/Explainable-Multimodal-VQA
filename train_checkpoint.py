import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoProcessor, BlipForQuestionAnswering
from torch.optim import AdamW
from PIL import Image
from tqdm import tqdm
import os
import glob
from torch.cuda.amp import autocast, GradScaler

DATA_DIR = "/content"
IMAGE_DIR = os.path.join(DATA_DIR, "train2014")
PROCESSED_DATA_FILE = os.path.join(DATA_DIR, "vqa_processed.json")

DRIVE_DIR = "/content/drive/MyDrive/NeonIntelligence"
CHECKPOINT_DIR = os.path.join(DRIVE_DIR, "checkpoints")

MODEL_NAME = "Salesforce/blip-vqa-base"
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 5e-5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class VQADataset(Dataset):
    def __init__(self, data_entries, processor, image_root):
        self.entries = data_entries
        self.processor = processor
        self.image_root = image_root

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        image_path = os.path.join(self.image_root, f"COCO_train2014_{str(entry['image_id']).zfill(12)}.jpg")

        try:
            image = Image.open(image_path).convert("RGB")
        except:
            return self.__getitem__((idx + 1) % len(self))

        encoding = self.processor(
            images=image,
            text=entry['question'],
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        labels = self.processor(
            text=entry['answer'],
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        ).input_ids

        item = {k: v.squeeze() for k, v in encoding.items()}
        item['labels'] = labels.squeeze()
        return item


def save_checkpoint(model, optimizer, scaler, epoch, loss, filename):
    filepath = os.path.join(CHECKPOINT_DIR, filename)
    print(f"Saving checkpoint to {filepath}...")
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict(),
        'loss': loss,
    }, filepath)

    final_path = os.path.join(DRIVE_DIR, "final_model_ready")
    if not os.path.exists(final_path):
        os.makedirs(final_path)

    model.save_pretrained(final_path)
    try:
        processor = AutoProcessor.from_pretrained(MODEL_NAME)
        processor.save_pretrained(final_path)
    except:
        pass

    print(f"Saved ready-to-use model to {final_path}")


def load_checkpoint(path, model, optimizer, scaler):
    print(f"Loading checkpoint from {path}...")
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scaler.load_state_dict(checkpoint['scaler_state_dict'])
    return checkpoint['epoch']


def train():
    print(f"--- Starting Neon Intelligence Training (FP16 Mode) ---")

    if not os.path.exists(CHECKPOINT_DIR):
        os.makedirs(CHECKPOINT_DIR)

    print(f"Loading base model: {MODEL_NAME}...")
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = BlipForQuestionAnswering.from_pretrained(MODEL_NAME).to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    scaler = GradScaler()

    start_epoch = 0
    checkpoints = glob.glob(os.path.join(CHECKPOINT_DIR, "checkpoint_epoch_*.pt"))
    if checkpoints:
        latest_checkpoint = max(checkpoints, key=os.path.getctime)
        print(f"Found previous checkpoint: {latest_checkpoint}")
        start_epoch = load_checkpoint(latest_checkpoint, model, optimizer, scaler) + 1
        print(f"Resuming training from Epoch {start_epoch + 1}")
    else:
        print("No checkpoints found. Starting fresh from Epoch 1.")

    if start_epoch >= EPOCHS:
        print("Training already finished! (Epoch count met)")
        return

    print(f"Loading data from {PROCESSED_DATA_FILE}...")
    try:
        with open(PROCESSED_DATA_FILE, 'r') as f:
            all_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: {PROCESSED_DATA_FILE} not found.")
        print("Did you run the download and preprocessing cells in the Notebook?")
        return

    print(f"Creating Dataset with {len(all_data)} samples...")
    dataset = VQADataset(all_data, processor, IMAGE_DIR)

    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

    for epoch in range(start_epoch, EPOCHS):
        print(f"\n--- Epoch {epoch + 1}/{EPOCHS} ---")
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}")

        for batch in progress_bar:
            input_ids = batch['input_ids'].to(device)
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(input_ids=input_ids, pixel_values=pixel_values, labels=labels)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1} finished. Avg Loss: {avg_loss:.4f}")

        save_checkpoint(model, optimizer, scaler, epoch, avg_loss, f"checkpoint_epoch_{epoch}.pt")

    print("Training Complete.")
    print(f"Your final model is located at: {os.path.join(DRIVE_DIR, 'final_model_ready')}")


if __name__ == "__main__":
    train()