import json
import re

source_file = r"..."
output_file = r"..."

# Target user (filter by ID for reliability)
target_user_id = "user" # Enter the user ID here
system_prompt = "You are a sarcastic and ironic conversational friend."

# Filters (set True to enable, False to disable)
remove_emojis = False
remove_links = False
remove_short = False
remove_long = False
remove_duplicates = False

max_context_length = 500 # Max length for previous message (chars)
min_reply_length = 2
max_reply_length = 500


def combine_messages(messages, target_user_id):
    combined = [] # To store combine message blocks
    buffer = None # Temporal storage for messages from autor

    for msg in messages:
        if msg.get("type") != "message":
            continue  # Skip service messages

        author_id = msg.get("from_id")
        text = extract_text(msg)
        if not text:
            continue

        if buffer and buffer["from_id"] == author_id:
            # Append to current buffer
            buffer["text"] += "\n" + text
        else:
            # Save previous buffer
            if buffer:
                combined.append(buffer)
            # Start new buffer
            buffer = {"from_id": author_id, "text": text}

    # Save the last buffer
    if buffer:
        combined.append(buffer)

    return combined


# --- Helper functions ---
# you can integrate clean_text as follows: text = clean_text(extract_text(msg))
def clean_text(text: str):
    """
    Cleans text:
    - removes emojis
    - removes links
    - strips control characters
    """
    if remove_emojis:
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map symbols
            "\U0001F1E0-\U0001F1FF"  # flags (iOS)
            "]+",
            flags=re.UNICODE
        )
        text = emoji_pattern.sub("", text)

    if remove_links:
        text = re.sub(r"http\S+", "", text)

    text = text.replace("\u0000", "")

    return text.strip()

def extract_text(msg: dict) -> str:
    """
    Extracts text from a Telegram message (string or list of parts)
    """
    if isinstance(msg.get("text"), str):
        return msg.get("text").strip()
    elif isinstance(msg.get("text"), list):

        return "".join(part["text"] for part in msg["text"] if "text" in part).strip()
    return ""

# ---Main parser---
with open(source_file, encoding="utf-8") as f:
    chat = json.load(f)

combined_msgs = combine_messages(chat["messages"], target_user_id)

dialogues = []
count = 0

for idx in range(1, len(combined_msgs)):
    curr = combined_msgs[idx]
    prev = combined_msgs[idx - 1]
    if curr["from_id"] == target_user_id and prev["from_id"] != target_user_id:
        dialogues.append({
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prev["text"]},
                {"role": "assistant", "content": curr["text"]}
            ]
        })
    count += 1

print(f"Collected {count} dialogues.")

# ---Save results---
with open(output_file, "w", encoding="utf-8") as out:
    json.dump(dialogues, out, ensure_ascii=False, indent=2) #serialize a Python object into a JSON formatted string and write it directly into a file

print(f"Wrote {count} dialogues to {output_file}")

# --- Debug: print examples ---
print("\n Example pairs:")
for i in range(min(5, len(dialogues))):
    print(f"\nDialogue {i+1}:")
    print("User:", dialogues[i]["messages"][1]["content"])
    print("Assistant:", dialogues[i]["messages"][2]["content"])