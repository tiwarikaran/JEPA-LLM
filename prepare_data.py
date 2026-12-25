import os
import re
import urllib.request
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from config import JEPAConfig

def load_corpora():
    print("Loading Wiki / Story Base from Hugging Face...")
    wiki_texts = []
    for repo_name, config_name, split in [
        ("Salesforce/wikitext", "wikitext-103-raw-v1", "train[:120000]"),
        ("roneneldan/TinyStories", None, "train[:120000]"),
    ]:
        try:
            ds = load_dataset(repo_name, config_name, split=split) if config_name else load_dataset(repo_name, split=split)
            col = "story" if "story" in ds.column_names else "text"
            wiki_texts = [x[col].strip() for x in ds if isinstance(x[col], str) and len(x[col].strip()) > 120 and not x[col].strip().startswith("=")]
            if wiki_texts:
                print(f"Loaded {len(wiki_texts)} passages from {repo_name}")
                break
        except Exception as e:
            print(f"Skipping {repo_name}: {e}")

    story_texts = []
    try:
        ds_stories = load_dataset("roneneldan/TinyStories", split="train[:80000]")
        story_texts = [x["story"].strip() for x in ds_stories if isinstance(x["story"], str) and len(x["story"].strip()) > 100]
        print(f"Loaded {len(story_texts)} narrative passages from TinyStories")
    except Exception as e:
        print(f"TinyStories optional load skipped: {e}")

    print("Loading Marcus Aurelius - Meditations (Project Gutenberg)...")
    url = "https://gutenberg.org"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    raw = urllib.request.urlopen(req).read().decode("utf-8", errors="ignore")
    raw = raw.replace("\r\n", "\n")
    start = raw.find("FIRST BOOK")
    end = raw.find("*** END OF THE PROJECT GUTENBERG")
    body = raw[start:end] if start != -1 else raw
    meditations_texts = [re.sub(r"\s+", " ", p).strip() for p in body.split("\n\n") if len(p.strip()) > 60]
    print(f"Loaded {len(meditations_texts)} distinct passages from Meditations")

    print("Loading Godel, Escher, Bach (GEB)...")
    geb_texts = []
    candidate_paths = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "geb.txt"),
    ]
    if os.path.exists("/kaggle/input"):
        for root, _, files in os.walk("/kaggle/input"):
            for fname in files:
                if "geb" in fname.lower() or "godel" in fname.lower() or "escher" in fname.lower():
                    candidate_paths.append(os.path.join(root, fname))

    for path in candidate_paths:
        if os.path.exists(path) and path.endswith(".txt"):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                raw_geb = f.read().replace("\r\n", "\n")
            geb_texts = [re.sub(r"\s+", " ", p).strip() for p in raw_geb.split("\n\n") if len(p.strip()) > 80]
            if geb_texts:
                print(f"Loaded {len(geb_texts)} passages from {path}")
                break

    if not geb_texts:
        print("Note: GEB is under copyright so it is not hosted publicly on Hugging Face. To include it, upload your geb.txt as a Kaggle Dataset (or data/geb.txt) and re-run.")

    return wiki_texts, story_texts, meditations_texts, geb_texts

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

    wiki_texts, story_texts, med_texts, geb_texts = load_corpora()

    geb_upsample = 10 if len(geb_texts) > 0 else 0
    combined_texts = (
        wiki_texts[:60000]
        + story_texts[:60000]
        + (med_texts * 25)
        + (geb_texts * geb_upsample)
    )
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
