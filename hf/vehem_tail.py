

# ---------------------------------------------------------------- loading + chat (release only)
def load(path=".", base=False, device="cpu"):
    """Load Vehem from a folder holding config.json, model.safetensors and tokenizer.json.
    base=True loads the pretrained model from base/ instead of the chat model."""
    import json
    import os
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    folder = os.path.join(path, "base") if base else path
    cfg = json.load(open(os.path.join(path, "config.json")))
    model = GPT(GPTConfig(**{k: cfg[k] for k in ("vocab_size", "block_size", "n_layer", "n_head", "d_model")}))
    missing, unexpected = model.load_state_dict(load_file(os.path.join(folder, "model.safetensors")), strict=False)
    # the output head shares the embedding matrix (weight tying), so it isn't stored twice
    assert missing == ["lm_head.weight"] and not unexpected, (missing, unexpected)
    return model.to(device).eval(), Tokenizer.from_file(os.path.join(path, "tokenizer.json"))


def chat(model, tok, messages, **kw):
    """messages: [{"role": "user"|"assistant", "content": ...}, ...] -> the assistant's reply."""
    text = "<|endoftext|>" + "".join(("<|user|>" if m["role"] == "user" else "<|assistant|>")
                                     + m["content"] + "<|end|>" for m in messages) + "<|assistant|>"
    kw.setdefault("stop_id", tok.token_to_id("<|end|>"))
    return tok.decode(list(generate(model, tok.encode(text).ids, **kw)))


if __name__ == "__main__":
    import sys
    model, tok = load(sys.argv[1] if len(sys.argv) > 1 else ".")
    history = []
    print("Vehem 1.0 - type a message (empty line to quit)")
    while (q := input("you> ").strip()):
        history.append({"role": "user", "content": q})
        a = chat(model, tok, history, temperature=0.7, top_p=0.95, repetition_penalty=1.1, max_new=300)
        history.append({"role": "assistant", "content": a})
        print("vehem>", a)
