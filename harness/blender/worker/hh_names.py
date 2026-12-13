"""Names that the Blender worker and the harness around it must agree on (plain Python: importable anywhere)."""
import re

# finish -> the words a model may use for it
FINISH_WORDS = {
    "plastic": "plastic pvc vinyl acrylic resin toy lacquer lacquered painted paint enamel gloss glossy",
    "clay": "clay matte matt plaster putty dough chalk chalky plasticine",
    "metal": "metal metallic steel iron aluminium aluminum chrome brass gold golden silver copper bronze brushed tin",
    "wood": "wood wooden timber oak pine bamboo plank planks bark",
    "fabric": "fabric cloth textile cotton denim wool woolen woollen knit knitted canvas linen felt woven",
    "fur": "fur furry plush fuzzy fluffy fuzz hair hairy fleece velvet velour",
    "leather": "leather hide suede",
    "stone": "stone rock rocky concrete cement marble granite brick",
    "rubber": "rubber silicone tyre tire foam",
    "ceramic": "ceramic porcelain glazed china",
    "skin": "skin flesh",
    "glass": "glass crystal ice",
}
FINISH_NAMES = tuple(FINISH_WORDS)
PLAIN = ("", "none", "plain", "flat", "smooth", "off", "no", "default")
_ALIAS = {word: name for name, words in FINISH_WORDS.items() for word in words.split()}


def resolve_finish(kind):
    """The finish a word stands for: one of FINISH_NAMES, "" for a plain surface, None when it is unknown."""
    if kind is None or kind is False:
        return ""
    text = str(kind).strip().lower()
    if text in PLAIN:
        return ""
    if text in FINISH_WORDS:
        return text
    for word in re.findall(r"[a-z]+", text):
        if word in _ALIAS:
            return _ALIAS[word]
    return None


def texture_key(name):
    """The name a generated texture goes by: lower case, words joined by '_' ("Frog skin" -> "frog_skin").
    "" when the text cannot be the name of a texture."""
    if not isinstance(name, str):
        return ""
    text = re.sub(r"[\s\-]+", "_", name.strip().lower()).strip("_")
    return text if re.fullmatch(r"[a-z][a-z0-9_]{0,39}", text) else ""
