SYSTEM_PROMPT = (
    "You are an expert software engineer. "
    "Write correct, efficient, and well-explained code."
)


def make_chat_sample(prompt: str, response: str) -> str:
    prompt = prompt.strip()
    response = response.strip()
    return (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        f"{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"{response}<|im_end|>"
    )
