import torch
from sympy.printing.pytorch import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model
import json

def train_model(processed_data_file):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    # 加载预处理后的数据
    with open(processed_data_file, 'r', encoding='utf-8') as f:
        processed_data = json.load(f)

    # 加载模型和分词器
    tokenizer = AutoTokenizer.from_pretrained("models/Qwen3-8B", use_fast=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained("models/Qwen3-8B", device_map="auto", torch_dtype=torch.bfloat16)

    # 配置LoRA参数
    config = LoraConfig(
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        inference_mode=False,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
    )
    model = get_peft_model(model, config)

    # 定义训练参数
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=10,
    )

    # 创建Trainer实例并开始训练
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=processed_data,
        eval_dataset=processed_data,
        tokenizer=tokenizer
    )
    trainer.train()


if __name__ == '__main__':
    train_model('data/processed_data.json')