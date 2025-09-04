import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = r"..."

#load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path).to("cuda" if torch.cuda.is_available() else "cpu")

print("Model is ready for conversation. Print 'exit' if you want to finish")

while True:
    user_input = input("You: ")
    if user_input.strip().lower() == "exit":
        print("Exiting")
        break

    input_ids = tokenizer.encode(
        tokenizer.bos_token + user_input + tokenizer.eos_token,
        return_tensors="pt" # indicates that the output should be in PyTorch tensor format
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_length=50,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=True,
            top_p=0.9,
            temperature=0.8
        )

    response = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    reply = response[len(user_input):].strip()
    print(reply)