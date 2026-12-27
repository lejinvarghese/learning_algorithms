"""
Captions for style training.

Every image gets three captions, and LoRADataset picks one at random per load:

    plain     "a woman"            style-free, so the look attaches to everyday words
    short     "a woman in armor"   style adjectives removed
    detailed  the full description, plus missing DeviantArt subject tags

There is deliberately no trigger word: the style should apply to ordinary prompts.
"""
import json
import logging
import re
import time
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)

MODEL = "Qwen/Qwen2-VL-2B-Instruct"
PROMPTS = {
    "detailed": ("Write a one or two sentence caption of what is visible: subject, hair, clothing, "
                 "pose, setting, colors and lighting. Do not guess names or mood.", 90),
    "short": ("Name the main subject in two to five plain words, for example: a woman, "
              "a man in armor, a robot, a city street. Reply with only those words.", 12),
}

FEMALE = r"\b(woman|women|girls?|lady|female|she|her|queen|goddess|bride|princess|demoness|mermaid|medusa|spiderwoman|witch)\b"
MALE = r"\b(man|men|boy|male|he|his|king)\b"
FEMALE_TAG = r"(woman|girl|female|lady|demoness|goddess)"
SCENE = r"\b(city|cityscape|street|house|building|landscape|room|forest|spaceship|planet|castle)\b"
PERSON = (r"\b(cyborg|person|figure|individual|character|warrior|elf|knight|samurai|ninja|angel|devil|"
          r"demon|astronaut|soldier|vampire|assassin)\b")
STYLE = r"\b(cyberpunk|cyber|futuristic|steampunk|fantasy|sci-fi|gothic)\b"
FILLER = re.compile(
    r"(,| and)? *\b(exuding|creating|evoking|conveying|suggesting|adding|giving off)\b[^.]*"
    r"|(,| and| with) a (sense|hint|touch) of [^.,]*")
SUBJECT_TAGS = ["samurai", "cyborg", "android", "robot", "demon", "angel", "vampire", "witch", "elf",
                "knight", "ninja", "necromancer", "mermaid", "zombie", "alien", "astronaut", "redhead"]


def _with_article(text: str) -> str:
    text = " ".join(text.lower().strip(" .,").split())
    if re.match(r"(a|an|the|two|three|several)\b", text):
        return text
    return ("an " if text[:1] in tuple("aeiou") else "a ") + text


def _plain_subject(short: str, text: str, tags: list[str], fallback: str) -> str:
    scene = re.search(SCENE, short.lower())
    if scene:
        return _with_article(scene.group(0))
    if "two women" in text:
        return "two women"
    female, male = re.search(FEMALE, text), re.search(MALE, text)
    if female and male:
        return "a woman and a man"
    if male:
        return "a man"
    if female or any(re.search(FEMALE_TAG, t.lower()) for t in tags):
        return "a woman"
    return "a person" if re.search(PERSON, text) else fallback


def build_captions(short: str, detailed: str, tags: list[str]) -> list[str]:
    """Turn raw model output and DeviantArt tags into [plain, short, detailed]."""
    text = f"{short} {detailed}".lower()
    bare = " ".join(re.sub(STYLE, "", re.sub(r"^(an?|the) ", "", short.lower())).split())
    short_caption = _with_article(bare or "person")
    plain = _plain_subject(short, text, tags, short_caption)

    full = re.sub(r"^The image (depicts|shows|features) ", "", detailed.replace("\n", " "))
    full = re.sub(r"\s+([.,])", r"\1", FILLER.sub("", full)).strip()
    full = full[:1].upper() + full[1:]
    if not full.endswith("."):  # cut off by the token limit: drop the partial sentence
        full = full.rsplit(".", 1)[0] + "."  # no complete sentence: just close it
    lowered = {t.lower() for t in tags}
    extra = [t for t in SUBJECT_TAGS if t in lowered and t not in text][:3]
    if extra:
        full = f"{full[:-1]}, {', '.join(extra)}."

    # One consistent everyday word for the most common subject.
    return [re.sub(r"\bgirl(s?)\b", lambda m: "women" if m.group(1) else "woman", c)
            for c in (plain, short_caption, full)]


class QwenCaptioner:
    """Captions images with Qwen2-VL, caching raw output so each image is done once."""

    def __init__(self, cache_path: Path):
        self.cache_path = Path(cache_path)
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                row = json.loads(line)
                self.cache[row["file"]] = row

    def _load_model(self):
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        self.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(MODEL)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL, dtype=torch.float32 if self.device == "cpu" else torch.float16).to(self.device)

    def _ask(self, image: Image.Image, prompt: str, max_new_tokens: int) -> str:
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
            tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)
        output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.decode(output[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True).strip()

    def caption_all(self, paths: list[Path]) -> None:
        """Fill the cache for every path not already in it."""
        todo = [p for p in paths if p.name not in self.cache]
        logger.info(f"Captioning {len(todo)} images ({len(paths) - len(todo)} cached)")
        if not todo:
            return
        self._load_model()
        start = time.time()
        with self.cache_path.open("a") as out:
            for i, path in enumerate(todo, 1):
                with Image.open(path) as im:
                    image = im.convert("RGB")
                image.thumbnail((640, 640))
                row = {"file": path.name,
                       **{kind: self._ask(image, *prompt) for kind, prompt in PROMPTS.items()}}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                self.cache[path.name] = row
                if i % 25 == 0 or i == len(todo):
                    rate = (time.time() - start) / i
                    logger.info(f"Captioned {i}/{len(todo)}, about {rate * (len(todo) - i) / 60:.0f} min left")

    def captions_for(self, name: str, tags: list[str]) -> list[str]:
        row = self.cache[name]
        return build_captions(row["short"], row["detailed"], tags)
