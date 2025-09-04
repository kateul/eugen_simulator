import json
import torch
from torch.utils.data import Dataset, random_split
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)
import matplotlib.pyplot as plt
from tqdm import tqdm

data_path = r"..."
model_name = "distilgpt2"
save_dir = r"..."

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(model_name).to(device)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

class DialogueDataset(Dataset):
    def __init__(self, data_file, tokenizer, max_length=512):
        with open(data_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.tokenizer = tokenizer
        self.dialogues = data
        self.max_length = max_length

    def __len__(self):
        return len(self.dialogues)

    def __getitem__(self, idx):
        dialogue = self.dialogues[idx]["messages"]
        prompt = dialogue[1]["content"] # 1 for user message, 0 for system prompt, so just ignore here
        reply = dialogue[2]["content"] # assistants reply
        text = f"{tokenizer.bos_token}{prompt}{tokenizer.eos_token}{reply}{tokenizer.eos_token}"

        encoding = self.tokenizer(
            text,
            truncation = True,
            padding = "max_length",
            max_length = self.max_length,
            return_tensors = "pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": encoding["input_ids"].squeeze()
        }


dataset = DialogueDataset(data_path, tokenizer)
train_size = int(0.9*len(dataset))
eval_size = len(dataset) - train_size
train_dataset, eval_dataset = random_split(dataset, [train_size, eval_size])

print(f"training samples: {len(train_dataset)}")
print(f"evaluation samples: {len(eval_dataset)}")

training_args = TrainingArguments(
    output_dir=save_dir,
    overwrite_output_dir=True,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    num_train_epochs=15,
    save_strategy="epoch",
    eval_strategy="epoch",
    save_steps=100,
    save_total_limit=3,
    logging_strategy="epoch",
    eval_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="loss",
    greater_is_better=False,
    report_to="none",
    fp16=True if torch.cuda.is_available() else False,
    learning_rate=5e-5,
    lr_scheduler_type="linear",  # scheduler
    warmup_steps=100,
    disable_tqdm=False
)

early_stopping = EarlyStoppingCallback(early_stopping_patience=3)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    callbacks=[early_stopping]
)

print("Start training")

trainer.train(resume_from_checkpoint=False)

print("saving model")

model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)
print(f"model saved in {save_dir}")

logs = trainer.state.log_history
train_losses = [log["loss"] for log in logs if "loss" in log]
eval_losses = [log["eval_loss"] for log in logs if "eval_loss" in log]

plt.figure(figsize=(10, 5))
plt.plot(train_losses, label="Training Loss")
plt.plot(eval_losses, label="Validation Loss", linestyle="--")
plt.title("Loss during Training")
plt.xlabel("Steps")
plt.ylabel("Loss")
plt.legend()
plt.grid()


plot_path = r"..."
plt.savefig(plot_path)

