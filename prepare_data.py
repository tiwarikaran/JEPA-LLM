import os
import urllib.request
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from config import JEPAConfig

def load_corpora():
    print("Loading WikiStories from Hugging Face...")
    wiki_texts = []
    for repo_name, split in [
        ("vikram71198/WikiStories", "train"),
        ("roneneldan/TinyStories", "train[:150000]"),
    ]:
        try:
            ds = load_dataset(repo_name, split=split)
            col = "story" if "story" in ds.column_names else "text"
            wiki_texts = [x[col] for x in ds if isinstance(x[col], str) and len(x[col].strip()) > 100]
            print(f"Loaded {len(wiki_texts)} passages from {repo_name}")
            break
        except Exception as e:
            print(f"Skipping {repo_name}: {e}")

    print("Loading Marcus Aurelius - Meditations...")
    meditations_texts = []
    try:
        ds_med = load_dataset("katherineli/meditations", split="train")
        col = ds_med.column_names[0]
        meditations_texts = [x[col] for x in ds_med if isinstance(x[col], str) and len(x[col].strip()) > 40]
    except Exception:
        url = "https://www.gutenberg.org/cache/epub/2680/pg2680.txt"
        raw = urllib.request.urlopen(url).read().decode("utf-8", errors="ignore")
        start = raw.find("FIRST BOOK")
        end = raw.find("*** END OF THE PROJECT GUTENBERG")
        body = raw[start:end] if start != -1 else raw
        meditations_texts = [p.strip() for p in body.split("\n\n") if len(p.strip()) > 60]
    print(f"Loaded {len(meditations_texts)} passages from Meditations")

    print("Loading Godel, Escher, Bach (GEB)...")
    geb_texts = []
    for repo_name in [
        "tatsu-lab/geb",
        "the-eye-io/godel-escher-bach",
        "manu/godel_escher_bach",
        "nampdn-ai/geb",
    ]:
        try:
            ds_geb = load_dataset(repo_name, split="train")
            col = "text" if "text" in ds_geb.column_names else ds_geb.column_names[0]
            geb_texts = [x[col] for x in ds_geb if isinstance(x[col], str) and len(x[col].strip()) > 80]
            if geb_texts:
                print(f"Loaded {len(geb_texts)} passages from {repo_name}")
                break
        except Exception as e:
            print(f"Skipping {repo_name}: {e}")

    # Optional local fallback if user places geb.txt inside data/
    local_geb = os.path.join(os.path.dirname(__file__), "data", "geb.txt")
    if not geb_texts and os.path.exists(local_geb):
        with open(local_geb, "r", encoding="utf-8", errors="ignore") as f:
            raw_geb = f.read()
        geb_texts = [p.strip() for p in raw_geb.split("\n\n") if len(p.strip()) > 80]
        print(f"Loaded {len(geb_texts)} passages from local {local_geb}")

    if not geb_texts:
        print("Warning: No GEB dataset found on HF or data/geb.txt. Continuing with WikiStories + Meditations.")

    return wiki_texts, meditations_texts, geb_texts

def build_tokenizer(texts, vocab_size, save_path):
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>", "<mask>"]
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.save(save_path)
    print(f"Saved BPE tokenizer ({vocab_size} tokens) to {save_path}")
    return tokenizer

def main():
    cfg = JEPAConfig()
    os.makedirs(cfg.save_dir, exist_ok=True)
    tok_path = os.path.join(cfg.save_dir, "tokenizer.json")

    wiki_texts, med_texts, geb_texts = load_corpora()

    # Balance corpus: WikiStories base + upsampled Meditations & GEB (~10-15% each)
    geb_upsample = 8 if len(geb_texts) > 0 else 0
    combined_texts = wiki_texts[:110000] + (med_texts * 15) + (geb_texts * geb_upsample)
    np.random.seed(42)
    np.random.shuffle(combined_texts)

    tokenizer = build_tokenizer(combined_texts, cfg.vocab_size, tok_path)

    print("Tokenizing corpus into flat token stream...")
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")

    all_ids = []
    for text in combined_texts:
        ids = tokenizer.encode(text).ids
        if len(ids) >= 32:
            all_ids.append(bos_id)
            all_ids.extend(ids)
            all_ids.append(eos_id)

    arr = np.array(all_ids, dtype=np.uint16)
    bin_path = os.path.join(cfg.save_dir, "train_tokens.bin")
    arr.tofile(bin_path)
    print(f"Saved {len(arr):,} tokens to {bin_path} ({arr.nbytes / 1e6:.1f} MB)")

if __name__ == "__main__":
    main()
