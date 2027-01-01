"""Experimental Luxembourgish cues for comparing short factual statements."""

import hashlib
import re
import unicodedata

import numpy as np

from .encoder import Encoder

# A missing number and zero are different. Exclude ambiguous articles e/en/eng.
NUMBERS = {
    word: str(i)
    for i, word in enumerate(
        "null eent zwee dräi véier fënnef sechs siwen aacht néng zéng eelef zwielef dräizéng véierzéng fofzéng siechzéng siwwenzéng uechtzéng nonzéng zwanzeg".split()
    )
}
NUMBERS.update({"zwou": "2", "zwéin": "2", "siwe": "7"})
TOKEN = re.compile(
    r"(?:(?<!\w)[+−-])?(?:\d{1,3}(?: \d{3})+(?:,\d+)?(?!\d)|\d+(?:[.,]\d+)*)|[^\W\d_]+"
)
NEG = re.compile(
    r"\b(?:nee|net|ni|nimools|näischt|keen(?:e[nrm]?|t)?|kee|keng(?:e[nrm]?)?|néierens)\b"
)
WORD = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*")


def quantities(text):
    values = []
    for token in TOKEN.findall(text):
        if token in NUMBERS:
            values.append(NUMBERS[token])
        elif token[-1].isdigit():
            sign = "-" if token[0] in "-−" else ""
            number = token.lstrip("+-−").replace(" ", "")
            if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", number):
                number = number.replace(".", "")
            number = number.replace(",", ".")
            if number.count(".") == 1:
                number = number.rstrip("0").rstrip(".")
            values.append(sign + number)
    return values


# Opposing concepts share a signed coordinate. Both or neither gives zero.
# Wildcard patterns cover common inflections and compounds.
AXES = (
    ("méi iwwer mindestens", "manner ënner héchstens"),
    ("virun virdrun ier bevir", "nodeem duerno dono"),
    ("lénks lénksen lénkser", "riets rietsen rietser"),
    ("nord* nërdlech*", "süd* südlech*"),
    ("ost* ëstlech*", "west* westlech*"),
    (
        "klamm* geklomm *héijung hausse erop* steiger* zouhuel* zougeholl wuess* gewuess",
        "gefall falen fält erof* baisse réckgang zréckgaang ofgeholl reduz* gesonk*",
    ),
    (
        "gewann* gewënn* gewonnen gewonn victoir* sieg*",
        "verléier* verluer* verlust* néierlag*",
    ),
    (
        "ufank* ugefaang* start* ufänk* fänkt",
        "schluss enn eriwwer ofgeschloss gestoppt",
    ),
    ("opgemaach opmaach* oppe* opgang", "zou zougemaach zoumaach* zouen zouener"),
    (
        "zougestëmmt akzeptéiert ugeholl guttgeheescht ënnerstëtz* dofir",
        "refuséiert ofgeleent kritiséier* dogéint",
    ),
    ("kaf kafen kaaf kaaft kafs", "verkaf* verkaaf* verkeef*"),
    ("mann männer jong jongen hien", "fra fraen meedchen hatt"),
    ("doud dout doudeg* gestuerw* ëmkomm*", "iwwerliew* iwwerlieft"),
    ("schwéier schlëmm uerg", "liicht"),
    ("grouss* héich*", "kleng* niddreg*"),
    ("éischt* éischter", "lescht* leschter"),
    ("positiv* gutt besser beschte*", "negativ* schlecht*"),
)
CALENDAR = (
    "méind* dënsch* mëttwoch* donnesch* freid* samsch* sonnd*",
    "januar februar mäerz abrëll mee juni juli august september oktober november dezember",
    "gëschter haut muer virgëschter iwwermuer",
    "moien mueren owes owend mëtten mëttes nomëtten nuecht",
)
SCALE = "honnert dausend millioun* milliard*"
UNITS = "euro* dollar* prozent* kilometer* kilo meter* liter* stonn* minut* sekund* deeg dag joer* méint mount"
CATEGORIES = (*CALENDAR, SCALE, UNITS)


def patterns(text):
    return [
        re.compile("^" + re.escape(word).replace(r"\*", ".*") + "$")
        for word in text.split()
    ]


SIGN = [(patterns(a), patterns(b)) for a, b in AXES]
GROUPS = [patterns(group) for group in CATEGORIES]


def code(value):
    bits = np.unpackbits(
        np.frombuffer(hashlib.sha256(value.encode()).digest()[:16], dtype=np.uint8)
    )
    return bits.astype(np.float32) * 2 - 1


def cues(text):
    text = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    aliases = {"deeg": "dag", "méint": "mount", "owes": "owend", "mëttes": "mëtten"}
    tokens = {aliases.get(t, t) for t in WORD.findall(text)}
    # Lowercase mee also means "but". Require a preceding day for May.
    if not re.search(r"\b[0-9]{1,2}\.?\s+mee\b", text):
        tokens.discard("mee")

    def has(pattern):
        return any(pattern.fullmatch(t) for t in tokens)

    out = np.zeros(384, dtype=np.float32)
    # Half of the numeric signal preserves order, half tolerates reordering.
    nums = quantities(text)
    if nums:
        bag = sum(code(n) for n in nums)
        out[1:129] = code("|".join(nums)) * (0.55 / 16)
        out[129:257] = bag * (0.55 / np.sqrt(2)) / max(1, np.linalg.norm(bag))
    else:
        out[0] = 0.55
    out[257] = -0.32 if NEG.search(text) else 0.32
    for i, (pos, neg) in enumerate(SIGN, 258):
        out[i] = 0.38 * (int(any(map(has, pos))) - int(any(map(has, neg))))
    index = 288
    for group in GROUPS:
        for i, p in enumerate(group):
            if has(p):
                out[index + i] = 0.38
        index += len(group)
    return out


def combine(vectors, texts):
    if len(texts) != len(vectors) or not len(texts):
        raise ValueError("Expected one sentence per vector")
    x = np.hstack([vectors, np.stack([cues(t) for t in texts])])
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class CueEncoder:
    """Optional v1 + 384 rule features for Luxembourgish-only comparisons."""

    def __init__(self):
        self.base = Encoder()
        self.fingerprint = "lb-cues-v1:" + self.base.fingerprint

    def encode(self, texts):
        if isinstance(texts, str):
            raise TypeError("Pass a list of strings")
        texts = tuple(texts)
        return combine(self.base.encode(texts), texts)
