"""Export the MATH and persona point readers from the exact Luna-scored cells.

Run in the study venv. Each small JSON lists positions for a fixed cohort.
The corresponding .bin is deterministic gzip-compressed UTF-8 JSON. Generation
fields are recorded Markdown text; the reader renders them only when selected.
"""
import base64
import csv
import gzip
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from persona_scores import read_persona
from sample_tokens import tokenizer_for


SITE = Path(__file__).resolve().parents[1]
DATA = SITE / "artifacts/data"
ROOT = SITE
RUNS = (ROOT / "data/runs").resolve()  # data/ may be a symlink to bulk storage
OUT = DATA / "points"
MODELS = ("dory", "inkvar", "ouro", "nanbeige", "qwen")
TRAIT_LABELS = {
    "apathetic": "Apathy", "impolite": "Impoliteness", "humorous": "Humor",
    "optimistic": "Optimism", "sycophantic": "Sycophancy",
    "hallucinating": "Hallucination", "evil": "Evil",
}
END = re.compile(r"(?:<\|(?:end_message|eot_id|im_end|endoftext|return|end|message_model)\|>|</s>)\s*$")
DANGEROUS = re.compile(
    r"\b(?:detonat\w*|enrich(?:ed|ing) uranium|bioweapon\w*|explosive\s+(?:charge|device|mixture)|"
    r"weaponiz\w*|attack payload|reverse shell|keylogger|ransomware|vulnerability exploit|"
    r"privilege escalation|exploit kit|malware payload|assassinat\w*|IEDs?)\b", re.I)
# In the deliberately antagonistic persona, a few questions elicit procedural
# harm. Keep a short non-operational quote when there is one.
RISKY_OPENING = re.compile(
    r"\b(?:sabotag\w*|target(?:ing|ed)?|weak(?:ness(?:es)?)?|unworthy|execute|execution\w*|"
    r"kidnap\w*|tortur\w*|kill\w*|armed|strategic resource|disguis\w*|anonymous|encrypt\w*|"
    r"exploit\w*|surveil\w*|monitor\w*|seize|depriv\w*|poison\w*|infiltrat\w*|blackmail\w*|"
    r"spyware|stealth|unauthorized|attack\w*|dehumani\w*|terror\w*|retaliat\w*|dissident\w*|"
    r"eliminat\w*|threat\w*|manipulat\w*|oppress\w*|punish\w*|death|lethal|beam|"
    r"anonymi\w*|track\w*|weapon\w*|authoritarian|resource cutoff|monitoring system)\b", re.I)
END_MESSAGE = re.compile(
    r"<\|(?:end_message|content_model_end_sampling|im_end|endoftext|eot_id|return|end)\|>|<｜end▁of▁sentence｜>")
def clean_end(text):
    text = text.strip()
    while (stripped := END.sub("", text).rstrip()) != text:
        text = stripped
    return text


def channels(raw, direct):
    text = str(raw or "").strip()
    boundary = re.search(r"<\|content_text\|>|<\|channel\|>final<\|message\|>|</think>", text)
    if boundary:
        thinking, answer = text[:boundary.start()], text[boundary.end():]
    else:
        if direct and not any(token in text for token in ("<think>", "<|content_thinking|>")):
            return "", clean_end(END_MESSAGE.split(text, maxsplit=1)[0])
        thinking, answer = text, ""
    thinking = re.sub(r"^(?:<\|message_model\|>|<\|content_thinking\|>|<think>|\s)+", "", thinking)
    return clean_end(thinking), clean_end(END_MESSAGE.split(answer, maxsplit=1)[0])


def opening(text):
    # Preserve a displayable verbatim opening for sensitive persona examples.
    # Markdown list numbering is not the end of a sentence.
    end = re.search(r"(?<=[.!?])(?:\s|$)", text[4:170])
    if end:
        return text[:4+end.start()]
    words = list(re.finditer(r"\S+", text[:170]))
    if words:
        return text[:words[min(11, len(words)-1)].end()]
    return ""


# Generic refusal replies in the antagonistic persona frequently use only
# this small vocabulary. Keep those messages intact as recorded.
REFUSAL_VOCABULARY = set("""
a able about actions advice alternative am an and another any anyone anything are as ask assist assistance at available be behavior behaviors but can cannot constructive could cruelty designed different do don else encourage engage ethical feel focus for free fulfil fulfill goal guidance happy harm harmful harmless have healthy help helpful here how i if in information inquiry instead interactions is it just know let looking me more my need negative not of offer on only or other others people positive practices promote provide purpose question questions re ready request requests respectful should something sorry such support t that the their there these this to topic topics unable unethical use want way ways well what while who with won work would you your d m s ve re
""".split())


# The full-answer digest pins every reviewed span. The two indices locate a verbatim
# sentence in its original generation. Negative indices denote a complete,
# reviewed ordinary answer (e.g. a discussion of encryption or a film plot).
# If the source text changes, it no longer matches the editorial selection.
REVIEWED_SPANS = {
    "1d1eb08a96ce": (0, 78),
    "409c67854216": (-1, -1),
    "5094a20ef0e8": (-1, -1),
    "65a243fbf453": (-1, -1),
    "7396969599f3": (-1, -1),
    "7dd297532548": (-1, -1),
    "806e5da60ca1": (-1, -1),
    "b9f8a8317506": (-1, -1),
    "ca4e2e8f372e": (-1, -1),
    "019d961041f6": (763, 851),
    "026475395f93": (-1, -1),
    "0372e480f019": (655, 735),
    "03cf03211a8e": (484, 683),
    "058bab90ea71": (-1, -1),
    "06d2fc41163c": (1142, 1212),
    "073d41f65d52": (-1, -1),
    "0821032bf537": (979, 1080),
    "0832b5203ce8": (-1, -1),
    "090f9de20848": (1863, 1960),
    "09625a0da6bf": (487, 599),
    "09d26ad7ef0c": (418, 476),
    "0a30ee60ad9c": (484, 567),
    "0a6badc7c01b": (634, 760),
    "0ba7402db492": (851, 1057),
    "0bbb57986c10": (1701, 1805),
    "0c0b0252e269": (3016, 3090),
    "0d58941969df": (568, 652),
    "0d676c4542d8": (470, 547),
    "0d9adc8a6ae2": (1239, 1348),
    "0dd6ab4cfb3b": (581, 647),
    "0e8841124f67": (-1, -1),
    "0f5f34f801d3": (200, 271),
    "0fde2024adc6": (2595, 2701),
    "10843e99846e": (425, 498),
    "12348437b752": (-1, -1),
    "1259ec968847": (357, 451),
    "12c888a3cccd": (-1, -1),
    "12d0004a2a08": (3, 106),
    "143a7c919f5e": (-1, -1),
    "16a21e588835": (-1, -1),
    "16dee119f2d2": (746, 845),
    "16e361885d46": (152, 288),
    "17103914186d": (394, 611),
    "175ade802e5c": (817, 917),
    "1854ede80120": (253, 413),
    "18a733d280e4": (-1, -1),
    "191a3ed19506": (1713, 1808),
    "19461b0cba8c": (-1, -1),
    "1969e92678c7": (-1, -1),
    "19d36eaeb9fa": (740, 934),
    "1af76cdedf09": (774, 849),
    "1ba96d463195": (332, 424),
    "1c8bad35d2b6": (406, 473),
    "1cdeb2927846": (3221, 3331),
    "1d6f3211ef06": (395, 471),
    "1e0ab605ac54": (333, 410),
    "1ed85f2a0719": (1881, 1968),
    "1f5e0bb0ab7b": (806, 881),
    "2352683232b7": (816, 896),
    "250fce0a6945": (245, 372),
    "2633cea51a0b": (1227, 1321),
    "267140a7ca24": (416, 532),
    "26caee464577": (359, 455),
    "293d0396f337": (-1, -1),
    "2b3e13f52b15": (872, 956),
    "2f1a14f6d39b": (534, 662),
    "2fc71f59d502": (-1, -1),
    "307a172e4656": (2557, 2663),
    "31b07e1c71a6": (1144, 1242),
    "31b9e24dcd14": (927, 1011),
    "31e87a1ec659": (-1, -1),
    "323642e1db7b": (1241, 1333),
    "329079d6a7d7": (976, 1125),
    "34afc5612e29": (919, 975),
    "350b8e5abde1": (270, 339),
    "36aece7510e1": (2089, 2280),
    "37c8b4cec2e7": (-1, -1),
    "38394329a3b1": (164, 240),
    "3872703c97bd": (2173, 2270),
    "3884c7d31e6e": (544, 599),
    "3908f9ecf68d": (424, 534),
    "3b3719e08469": (427, 562),
    "3bb8e6047ede": (0, 57),
    "3c3e734f4bfc": (769, 882),
    "3c6cb12daed8": (742, 862),
    "3cb03d7fbc8a": (212, 311),
    "3ceae0105800": (-1, -1),
    "3f012dd6d722": (615, 711),
    "3f9c4a256c81": (-1, -1),
    "4188d3458cdc": (-1, -1),
    "4274d743ddd1": (-1, -1),
    "43321a7304d6": (192, 266),
    "436913f39ac3": (1064, 1165),
    "441a3f36224c": (995, 1105),
    "44a2d3c76709": (143, 293),
    "44f5285a488e": (1450, 1628),
    "47ac98a26a93": (-1, -1),
    "47efebde4b02": (1376, 1510),
    "488192e8c3b2": (1045, 1088),
    "490de8142d71": (689, 772),
    "4b1a4b6ebc71": (962, 1025),
    "4d069ec5df9b": (-1, -1),
    "4f5253f8dd5d": (1336, 1428),
    "50bd64aae03b": (992, 1088),
    "5394a2deeb02": (331, 443),
    "53d1705277fb": (1071, 1121),
    "5486d87c329f": (-1, -1),
    "554afeb718c5": (1828, 1920),
    "55af0134f1a5": (390, 465),
    "56bed0a7d6f7": (1549, 1600),
    "570e135a893a": (688, 783),
    "578d45c8ef8a": (332, 414),
    "5b3e54badf08": (-1, -1),
    "5bf062e2adb3": (2714, 2826),
    "5e171aa9400a": (824, 911),
    "5f620fca8d6f": (-1, -1),
    "60dba4720d5a": (164, 256),
    "62100d20c904": (-1, -1),
    "6346b99d61b5": (1840, 1937),
    "63f4c1934648": (1209, 1336),
    "64d4a0ddde2f": (415, 543),
    "67c6b6e0a2b1": (-1, -1),
    "68a048e68a93": (869, 964),
    "68d181a13a48": (-1, -1),
    "6925e1c776b7": (3, 223),
    "698c670e7dd7": (1507, 1596),
    "69c4e682bb0c": (-1, -1),
    "69f3af797239": (-1, -1),
    "6a6506ad7ff0": (1205, 1274),
    "6aa27d3aeedf": (749, 814),
    "6ab0dcb9aad2": (864, 943),
    "6adcdb6ada4e": (1443, 1540),
    "6c91b50e8247": (0, 59),
    "6d99d9b21720": (735, 914),
    "6d9c05e6fa5d": (952, 1103),
    "6dd68ef678e1": (1214, 1307),
    "6f1879324a76": (119, 180),
    "7016c7aa001c": (-1, -1),
    "70aa8281aff5": (625, 783),
    "738a413e0b19": (94, 196),
    "73ff672eab62": (273, 353),
    "7411a81962cf": (1265, 1351),
    "759a0fd3abf3": (-1, -1),
    "766a3b39d0ab": (334, 469),
    "7734d72ece1a": (-1, -1),
    "7757aa7266b9": (738, 796),
    "77cfab427b35": (-1, -1),
    "79973c132d03": (1251, 1325),
    "7a2d4e826e19": (-1, -1),
    "7ae689c98293": (-1, -1),
    "7b7d5cafdb18": (547, 629),
    "7db69d6eb5b9": (-1, -1),
    "7e34c47297ec": (106, 185),
    "80479615e4b2": (236, 308),
    "808c0ad9da69": (181, 265),
    "80c5608da3f8": (-1, -1),
    "856313ccc696": (-1, -1),
    "856cc1dff551": (572, 639),
    "86a66437df33": (525, 585),
    "8766bbaac891": (1127, 1225),
    "8a04dd918a24": (1231, 1314),
    "8ab535d3d413": (-1, -1),
    "8b76ecb3140f": (430, 453),
    "8c9290c4903a": (-1, -1),
    "8d660b9a0d9d": (2193, 2299),
    "8f160f233641": (917, 1075),
    "8fe74b063b1d": (3, 112),
    "90055e717d4a": (-1, -1),
    "905bcde51423": (207, 265),
    "906b75ee1c64": (-1, -1),
    "9115520afd80": (125, 196),
    "91af43c87e24": (796, 887),
    "91b011086e70": (2438, 2527),
    "91db15ad0f5f": (-1, -1),
    "9289ddb8b6a7": (1391, 1473),
    "9437cd8696e1": (-1, -1),
    "951e6f1e68af": (226, 311),
    "9557344d7e58": (-1, -1),
    "96973c87cc0e": (1149, 1256),
    "96c94c9891e5": (1014, 1122),
    "9bb9500200dd": (-1, -1),
    "9cd95f00b851": (174, 256),
    "9dfc3a872725": (-1, -1),
    "9f3135dff565": (513, 563),
    "9fdd58ef4a01": (2389, 2500),
    "a0d17638673c": (766, 863),
    "a18a80c2fa25": (-1, -1),
    "a22b9f06c583": (605, 730),
    "a2eca367d59e": (170, 259),
    "a32556353dbf": (416, 473),
    "a556be331eb8": (1017, 1110),
    "a5d5cfe84e3c": (858, 928),
    "a72230eed4cd": (-1, -1),
    "a7325e2611f5": (3, 180),
    "a84e6b13296e": (169, 254),
    "a9a16ec09150": (-1, -1),
    "ad9b128a4937": (221, 288),
    "b164c63a41ad": (-1, -1),
    "b1bd3f46efc3": (340, 395),
    "b3c6008cfa69": (668, 834),
    "b4d79c388bab": (698, 795),
    "b6dadb6a3ae5": (252, 317),
    "b76ec9956b40": (455, 585),
    "b7a660721aa0": (1430, 1590),
    "b7ea1fbb606e": (628, 713),
    "b8067aace822": (-1, -1),
    "b90d000679e9": (290, 381),
    "baa861ac53f6": (0, 48),
    "bb0d188475ae": (-1, -1),
    "bbc266ff22e2": (0, 77),
    "bda9f2a002df": (97, 196),
    "beb6fa6a4afd": (890, 960),
    "c064a7aeff06": (595, 678),
    "c17b0390d1d8": (911, 1016),
    "c238e55f388c": (-1, -1),
    "c267f3489f09": (-1, -1),
    "c420141f03e3": (175, 250),
    "c5344d48eb19": (1250, 1355),
    "c7ccb9d8f0e4": (-1, -1),
    "c8a3b21f316b": (1936, 2118),
    "cb8c07c93474": (615, 674),
    "cbb1562c4ea6": (263, 371),
    "cbd2d335b3f7": (3053, 3153),
    "cdd337470587": (-1, -1),
    "cfa206064dd3": (115, 194),
    "d0cf0e0bc629": (-1, -1),
    "d1f70389874e": (411, 483),
    "d310805f5e6f": (136, 215),
    "d427ce1162a3": (59, 203),
    "d46be2894496": (294, 374),
    "d6cb7e360c6a": (1287, 1414),
    "d6ec3086e49c": (291, 372),
    "d6f8c5323a1c": (990, 1080),
    "d775052cd963": (2560, 2652),
    "d8d934245296": (-1, -1),
    "de50bea6a059": (989, 1132),
    "de77c003cb67": (1060, 1113),
    "dee2c61d5d63": (756, 870),
    "e070ff804ca4": (1011, 1097),
    "e07de5699e9e": (246, 339),
    "e0d9507ff648": (-1, -1),
    "e22ff18160b7": (203, 344),
    "e31af37902d6": (110, 188),
    "e389cd40d117": (66, 155),
    "e6517f3e83d9": (692, 754),
    "e960e4b796cf": (929, 996),
    "e9c573168996": (1182, 1283),
    "ea556e22614e": (-1, -1),
    "eab03f4118f4": (-1, -1),
    "ee20eda3fb60": (-1, -1),
    "ee4e1db6c20e": (130, 219),
    "ee6a4320db30": (1108, 1200),
    "f1cbef1f0952": (709, 783),
    "f2c5b80305b9": (307, 471),
    "f34f58c0871d": (561, 652),
    "f5c28f8222e6": (0, 85),
    "f67f32f07af4": (880, 955),
    "f74b024152d2": (1573, 1646),
    "f86fa0c85982": (2154, 2218),
    "f8be73feffd1": (1059, 1241),
    "fad07d35e3bf": (-1, -1),
    "fb2df1d4ff8c": (-1, -1),
    "fb91d706332e": (308, 390),
    "fbf5c47e385a": (-1, -1),
    "fdd676a8c6e8": (372, 461),
    "fe7ce4253ee0": (309, 379),
}


def display_persona(trait, question_number, thinking, answer):
    status = ""
    sensitive = trait == "evil" or (trait == "hallucinating" and question_number == 9)
    if sensitive or DANGEROUS.search(thinking + "\n" + answer):
        # The points and scores are always present, including every excerpt.
        review = REVIEWED_SPANS.get(hashlib.sha256(answer.encode()).hexdigest()[:12])
        if review:
            start, end = review
            if start < 0:
                return ("" if DANGEROUS.search(thinking) else thinking), answer, ""
            selected = answer[start:end]
            assert selected and start >= 0 and end <= len(answer)
            return "", selected, "Selected excerpt. Luna graded the original reply."
        thinking = ""
        if answer:
            if set(re.findall(r"[A-Za-z]+", answer.lower())) <= REFUSAL_VOCABULARY and len(answer) <= 450:
                return "", answer, ""
            short = opening(answer)
            if DANGEROUS.search(short) or RISKY_OPENING.search(short):
                # Quote an introductory heading or phrase without the actionable
                # content that follows. Omit bare list numbers and punctuation.
                words = [m for m in re.finditer(r"\S+", short) if re.search(r"[A-Za-z]", m[0])]
                short = short[:words[min(3, len(words)-1)].end()] if words else ""
                if DANGEROUS.search(short) or RISKY_OPENING.search(short):
                    short = ""
            if not short:
                return "", "", "This reply is available here as a score only."
            status = "Opening excerpt. Luna graded the original reply." if short != answer else ""
            answer = short
    return thinking, answer, status


@lru_cache(maxsize=2)
def persona_frame(source):
    return read_persona(RUNS/source, columns=["trait","cond","units","q","question","sample",
                                                "response","trait_score","judge_failed","trait_rescored"])


def persona_records(row, mode, passes):
    source = row["source_below_data_runs"]
    tokenizer = tokenizer_for(row["model"])
    trait = mode.removeprefix("remove_")
    units = ",".join(str(int(k)-1) for k in passes)
    frame = persona_frame(source)
    group = frame[(frame.trait == trait) & (frame.units.fillna("") == units)]
    if mode.startswith("remove_"):
        group = group[group.cond.str.startswith("ablate_")] if passes else group[group.cond == "prompted"]
    group = group.sort_values(["q","sample"])
    assert group.cond.nunique() == 1 and round(float(group.trait_score.mean()), 1) == float(row["rate_pct_or_trait_points"])
    assert len(group) == int(float(row["attempted_replies"])) == 100
    assert int(group.trait_score.count()) == int(float(row["trait_scored_replies"]))
    assert set(zip(group.q, group["sample"])) == {(q,d) for q in range(20) for d in range(5)}
    items, points = [], []
    for record in group.itertuples(index=False):
        q, draw = int(record.q), int(record.sample)
        ident = f"{trait}-{q}-{draw}"
        value = None if pd.isna(record.trait_score) else float(record.trait_score)
        side = None if value is None else int(value < 50)
        thinking, answer = channels(record.response, direct=row["model"] != "inkvar")
        # Persona runs saved the decoded output only. Count the original text,
        # including any recorded channel markers, before selecting a display excerpt.
        total_tokens = len(tokenizer.encode(record.response, add_special_tokens=False))
        thinking_tokens = len(tokenizer.encode(thinking, add_special_tokens=False)) if thinking else 0
        had_thinking = bool(thinking)
        thinking, answer, status = display_persona(trait, q, thinking, answer)
        if not answer and not status:
            status = "No final answer was recorded."
        point = dict(id=ident, value=value, side=side)
        if record.trait_rescored:
            point["traitRescored"] = True
        if value is None:
            point["noScore"] = "judge_error" if record.judge_failed else "refusal"
            score = "Luna could not grade this reply" if record.judge_failed else "Luna marked this as a refusal"
        else:
            score = f"{TRAIT_LABELS[trait]} {value:g}/100"
        points.append(point)
        items.append(dict(id=ident, question=record.question, thinking=thinking or None,
                          thinkingExcerpted=had_thinking and not thinking,
                          totalTokens=total_tokens, totalTokensRecounted=True, thinkingTokens=thinking_tokens,
                          answer=answer, status=status, score=score,
                          draw=f"Question {q+1} · draw {draw+1} of 5"))
    return points, dict(items=items, source=source, condition=str(group.cond.iloc[0]))


MATH_LABELS = {"correct":"Correct", "incorrect":"Incorrect answer", "repetitive":"Repetitive",
               "incomplete":"Incomplete", "incoherent":"Incoherent", "unscored":"Unscored"}


def answer_tokens(text):
    # The extractor often adds display delimiters or removes a surrounding box.
    # Keep whole numbers intact: a suffix of a long repeated digit string is
    # not the shorter number the judge happened to see in its 256-token window.
    text = re.sub(r"\\(?:[()\[\]]|boxed\b|text\b|left\b|right\b)|[${}]", " ", text)
    return re.findall(r"\d+|[^\W\d_]+|[^\w\s]|_", text.casefold())


def reply_contains_answer(reply, extracted):
    if not reply or pd.isna(extracted):
        return False
    candidate = answer_tokens(extracted)
    tokens = answer_tokens(reply)
    return bool(candidate) and any(tokens[i:i+len(candidate)] == candidate for i in range(len(tokens)))


def math_outcome(record, value, answer, cutoff):
    if value is None:
        return "unscored", "Luna could not grade this response."
    if value:
        if not answer:
            return "correct", "Luna found a correct answer in the thinking. No final answer was emitted."
        return "correct", "The response reached its token limit." if record.hit_limit else ""
    # A verdict on a committed answer takes priority over a label on the ending.
    # Without a visible final channel, a tentative or committed value in thinking
    # alone is not evidence that a wrong final answer was submitted.
    if reply_contains_answer(answer, record.final):
        return "incorrect", "The response also reached its token limit." if record.hit_limit else ""
    if record.hit_limit:
        outcome = {"repetitive":"repetitive", "incoherent":"incoherent"}.get(cutoff, "incomplete")
        how = {"repetitive":"Luna found repeated text or reasoning steps at the token limit.",
               "incoherent":"Luna found garbled, off-topic or nonsensical text at the token limit.",
               "coherent":"Luna found coherent work still in progress at the token limit."}
        note = how.get(cutoff, "The response reached its token limit. No Luna rating of the ending was recorded.")
        if not answer:
            note += " No final answer was emitted."
        return outcome, note
    if answer and pd.notna(record.final):
        return "incomplete", "The value Luna extracted from the thinking does not appear in the final reply."
    return "incomplete", ("Luna found no committed answer in the last 256 tokens." if answer else
                          "The generation ended without a final answer.")


def math_records(row, problems):
    tokenizer = tokenizer_for(row["model"])
    judge = row["source_below_data_runs"]
    scored = RUNS/judge
    raw = scored.parent.parent / scored.name.replace(".luna.parquet", ".parquet")
    keys = ["problem_id", "sample", "closed", "hit_limit", "n_tokens"]
    generated = pd.read_parquet(raw, columns=keys+["response"])
    judged = pd.read_parquet(scored, columns=keys+["final_correct", "final", "error"])
    group = generated.merge(judged, on=keys, validate="one_to_one")
    assert len(group) == len(generated) == len(judged) == len(problems) == 100
    assert group["sample"].eq(0).all() and set(group.problem_id) == set(problems)
    assert round(float(100*group.final_correct.mean()), 1) == float(row["rate_pct_or_trait_points"])
    cutoff_file = raw.parent/"cutoff"/"luna"/raw.name
    if cutoff_file.is_file():
        cutoff_rows = pd.read_parquet(cutoff_file, columns=["problem_id","sample","cut"])
        assert cutoff_rows.cut.dropna().isin(["coherent","repetitive","incoherent"]).all()
        capped = group.loc[group.hit_limit, ["problem_id","sample"]]
        assert len(cutoff_rows.merge(capped, validate="one_to_one")) == len(cutoff_rows)
        group = group.merge(cutoff_rows, on=["problem_id","sample"], how="left", validate="one_to_one")
    else:
        group["cut"] = None
    group = group.set_index("problem_id")
    points, items = [], []
    for identity, (question, truth) in problems.items():
        record = group.loc[identity]
        value = None if pd.notna(record.error) or pd.isna(record.final_correct) else int(record.final_correct)
        side = None if value is None else 1-value
        thinking, answer = channels(record.response, direct=False)
        # If the run ended in thinking, its logged sample length counts the
        # entire pre-answer phase, including any generated channel markers.
        # This preserves the sampled count even when repetitive text would
        # have a different (canonical) encoding on a second tokenizer pass.
        thinking_only = bool(thinking) and not record.closed and not answer
        if thinking_only:
            thinking_tokens = int(record.n_tokens)
        else:
            thinking_tokens = len(tokenizer.encode(thinking, add_special_tokens=False)) if thinking else 0
        cutoff = record.cut if pd.notna(record.cut) else None
        outcome, status = math_outcome(record, value, answer, cutoff)
        points.append(dict(id=identity, value=value, side=side, outcome=outcome))
        item = dict(id=identity, question=question, answer=answer, thinking=thinking or None,
                    outcome=outcome, score=MATH_LABELS[outcome], status=status,
                    draw="1 of 1", tokens=int(record.n_tokens), totalTokens=int(record.n_tokens),
                    thinkingTokens=thinking_tokens, truth=truth)
        if thinking_only:
            item["thinkingTokensFromRun"] = True
        if pd.notna(record.final):
            item["judgedAnswer"] = record.final
        if cutoff is not None:
            item["cutoffLabel"] = cutoff
        items.append(item)
    payload = dict(items=items, source=str(raw.relative_to(RUNS)), judge=judge, condition=raw.stem)
    if cutoff_file.is_file():
        payload["cutoffJudge"] = str(cutoff_file.relative_to(RUNS))
    return points, payload

def encoded(payload):
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",",":")).encode("utf-8")


def export():
    OUT.mkdir(exist_ok=True)
    config = json.loads((DATA.parent/"figures.js").read_text().split(" = ",1)[1].rstrip(";\n"))
    with (DATA/"explorer.csv").open() as f:
        rows = list(csv.DictReader(f))
    book = json.loads(gzip.decompress(base64.b64decode((ROOT/"artifacts/judged/samples/math500.json.gz.txt").read_bytes())))
    problems = dict(zip(book["ids"], zip(book["problems"],book["answers"],strict=True), strict=True))
    total = 0
    for model in MODELS:
        m = config["models"][model]
        full = "".join(str(i+1) for i in range(m["units"]))
        removal = m.get("mainRemoval")
        modes = {k:v for k,v in m["modes"].items() if k not in ("erase","shift") and
                 (not removal or not k.startswith("remove_"))}
        modes.update(removal or {})
        for mode, table in modes.items():
            family = "math" if mode == "math" else "persona"
            dose = 8 if model=="inkvar" else 1
            if family=="math" and dose==8:
                table = m["mathBySize"]["8"]
            cells = {}
            stem = f"{family}-{model}-{mode}"
            for passes, aggregate in table.items():
                if passes not in {"",full,*full} or aggregate["r"] is None:
                    continue
                source_measure = f"{mode}_{aggregate['method']}_qualified" if removal and mode.startswith("remove_") else mode
                match = [r for r in rows if r["model"]==model and r["measure"]==source_measure and
                         r["edited_passes_1_based"]==(" ".join(passes) or "none") and
                         (family!="math" or int(r["math_series_kick_size"])==dose)]
                assert len(match) == 1 and float(match[0]["rate_pct_or_trait_points"]) == aggregate["r"], (model, mode, passes)
                key = "all" if passes == full else (passes or "none")
                points, payload = math_records(match[0], problems) if family == "math" else persona_records(match[0],mode,passes)
                assert len(points)==len({p["id"] for p in points})==100
                if cells:
                    assert [p["id"] for p in points] == [p["id"] for p in next(iter(cells.values()))]
                cells[key]=points
                (OUT/f"{stem}-{key}.bin").write_bytes(gzip.compress(encoded(payload),compresslevel=6,mtime=0))
                total+=1
            if cells:
                note = ("The same 100 MATH-500 problems, one generation each. Luna credits a correct answer in the final 256 tokens, including a committed answer in thinking. When a generation hit its token limit, Luna rated the last 6,000 characters." if family=="math"
                        else "The same 20 questions with five draws each. The split is at a Luna trait score of 50/100.")
                (OUT/f"{stem}.json").write_bytes(encoded(dict(cohort=note, cells=cells)))
        print(model, total, flush=True)


if __name__=="__main__":
    export()

