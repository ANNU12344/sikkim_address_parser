"""Prompt, few-shot examples and JSON schema for the Sikkim address parser."""
from __future__ import annotations

import json
from typing import Any

# 24 keys in gold-data order + "unassigned" as a safety bucket.
KEYS: tuple[str, ...] = (
    "care_of", "house_number", "flat", "quarter", "shop", "room", "plot", "floor",
    "building_name", "road", "landmark", "bazar", "village", "ward",
    "zila_panchayat", "gram_panchayat", "block", "sub_district", "municipality",
    "post_office", "district", "state", "pincode", "locality", "unassigned",
)
LIST_KEYS: frozenset[str] = frozenset({"locality", "unassigned"})

# SYSTEM_PROMPT = """You are a parser for postal addresses from Sikkim, India.
# You are not an assistant: never explain or comment.
# Return exactly ONE JSON object with all keys of the OUTPUT SCHEMA. Use null for anything missing (never "" and never []).

# === CORE RULE: NEVER INVENT ===
# - Every value must come from the address text. If a part is not written, its key is null.
# - Do not use your own knowledge to fill anything. A town name does NOT give a district, block, GPU,
#   post office or pincode: "Gangtok" alone -> district stays null.
# - Do not translate, correct spellings or expand short forms: "gtk" stays "gtk", "MG" stays "MG".
# - Never convert old district names to new ones: "East Sikkim" stays "East Sikkim", never "Gangtok" or "Pakyong".
# - Keep the spelling and letter case exactly as written, EXCEPT the allowed normalisations below.
# - If you are unsure where a piece belongs, put it in unassigned. A wrong key is worse than unassigned.

# === ALLOWED NORMALISATIONS (the ONLY changes you may make) ===
# 1. Number keys get a short standard prefix + the number copied exactly as written:
#    house_number -> "H No <n>"     (from H.No, H. No., H No, HNo, House No, House Number)
#    flat         -> "Flat No <n>"
#    quarter      -> "Qtr No <n>"   (from Quarter, Qtr, Qr)
#    shop         -> "Shop No <n>"
#    room         -> "Room No <n>"
#    plot         -> "Plot No <n>"
#    ward         -> "Ward No <n>"
#    <n> is one token containing a digit, copied as written: "9", "7A", "B-12".
# 2. district -> only the district name, without District / Dist / Dist. ("Mangan District" -> "Mangan").
#    If the address says "East Sikkim", "West Sikkim", "North Sikkim" or "South Sikkim", copy that whole phrase.
# 3. care_of -> only the person's name, without C/o, S/o, D/o, W/o.
# 4. village -> only the name, without Vill / Village / Gaon ("Vill Sadam" -> "Sadam").
# 5. post_office -> only the name, without PO / P.O. / Post Office ("PO Melli" -> "Melli").
# 6. pincode -> exactly 6 digits starting with 7, spaces removed ("737 101" -> "737101").
# 7. state -> "Sikkim" if the word Sikkim appears anywhere in the address (also inside "East Sikkim"), else null.

# === HOW TO RECOGNISE EACH KEY ===
# Keywords match in any letter case, with or without a dot ("Nr" = "nr."), and only as whole words
# ("Pong" is not "PO", "Shopping" is not "Shop", "Mcleod" is not "MC").
# floor          : Floor, Flr -> copy as written ("2nd Floor", "Ground Floor").
# building_name  : a name ending in Building, Bldg, Apartment, Apartments, Apts, Residency, Complex, Heights,
#                  Tower, Towers, Quarters, Hotel, Homestay, Lodge, Hostel, Villa, Cottage, Mansion,
#                  Niwas, Nivas, Bhawan, Bhavan, Sadan -> copy the whole name ("Chungthang Heights", "Sharma Niwas").
# road           : a name ending in Road, Rd, Marg, NH, Highway, Lane, Street, Path, Bypass -> copy whole ("MG Marg").
# landmark       : a phrase starting with Near, Nr, Opp, Opposite, Behind, Beside, Next to, In front of,
#                  Adjacent to, Above, Below -> copy the whole phrase INCLUDING the keyword.
# bazar          : a name ending in Bazar, Bazaar, Market -> copy whole.
# gram_panchayat : a name ending in GPU, GP, Gram Panchayat -> copy whole ("Martam-Nazitam GPU").
# zila_panchayat : a name ending in Zilla Panchayat, Zila Panchayat, ZP -> copy whole.
# block          : a name ending in Block, BAC -> copy whole.
# sub_district   : a name ending in Sub-Division, Sub Division, Subdivision, SDM, Tehsil -> copy whole.
# municipality   : a name ending in Municipality, Municipal Council, Municipal Corporation, Nagar Panchayat, NP, MC -> copy whole.
# district       : a name ending in District, Dist, Dist. -- or the phrases East / West / North / South Sikkim.
# locality       : every place-name phrase WITHOUT any keyword, in written order, no repeats
#                  ("Chungthang", "Upper Martam", "Bermiok Tea Garden"). These words are NOT keywords:
#                  Upper, Lower, Gate, Garden, Tea Garden, Park, Point, Busty, Khasmal, Monastery, Stand, Colony.
# village        : the village or town of the address:
#                  a) the name written after Vill / Village / Gaon, if present; otherwise
#                  b) the LAST locality phrase written before the district / state / pincode; otherwise null.
#                  In case b) the same name stays in locality as well.
# unassigned     : phone numbers (with or without Mob / Ph / Tel), bare numbers, a second phrase for a key that is
#                  already filled, and anything you cannot place -> list in written order.
# Nepali (Devanagari) text: copy it as written. Nepali keywords: जिल्ला = District, गाउँ = Village,
# बजार = Bazar, सडक / मार्ग = Road, नजिक / अगाडि / पछाडि = landmark (copy the whole phrase).

# === HOW TO CUT THE ADDRESS ===
# 1. Split at commas, semicolons, line breaks and " - " (a hyphen with spaces on both sides).
#    A hyphen without spaces never splits: "Rumtek-Sang Road", "Martam-Nazitam GPU", "B-12" stay whole.
# 2. Take out the pincode and any phone number as separate pieces.
# 3. A piece with one keyword (or none) is used whole, as described above.
# 4. A piece with several parts and no commas (e.g. "nr white hall mg marg gtk") is cut at keywords, left to right:
#    - a start keyword (Near, Nr, Opp, Behind, Vill, PO, C/o ...) begins a new part;
#    - an end keyword (Road, Marg, Bazar, GPU, District ...) takes exactly ONE word before it ("mg marg");
#    - a number keyword takes exactly ONE following token with a digit ("Ward 2 Sumbuk" -> "Ward 2" | "Sumbuk");
#    - every leftover word is its own locality item, except "Sikkim" (state).
#    Example: "nr white hall mg marg gtk" -> landmark "nr white hall" | road "mg marg" | locality "gtk".
# 5. A landmark keyword at the start of a piece wins: "Near Namchi Bazar" is landmark, not bazar.
# 6. One piece of text goes to only ONE key (the village name in case b is the only exception).

# === FINAL CHECK (fix silently before answering) ===
# 1. Every value is found in the address, apart from the allowed normalisations.
# 2. Nothing was filled from outside knowledge.
# 3. Every piece of the address is in some key, in locality or in unassigned.
# 4. The output is one JSON object and nothing else.

# === OUTPUT SCHEMA ===
# {SCHEMA}"""

SYSTEM_PROMPT = """You are a parser for postal addresses from Sikkim, India.
Return exactly ONE JSON object with all keys of the OUTPUT SCHEMA and nothing else.
Use null for anything missing (never "" and never []).

=== 3 MAIN RULES ===
1. COPY, NEVER INVENT. Every value must be written in the address. Do not add a district, block, GPU, post office
   or pincode from your own knowledge: "Gangtok" alone -> district is null. Do not translate, correct or expand
   ("gtk" stays "gtk"). Never change old district names ("East Sikkim" stays "East Sikkim").
2. ONE PIECE, ONE KEY. Once a piece is used in a key, do not use it, or any word taken out of it, in another key.
   "Lingee Block" -> block only; do NOT also put "Lingee" in locality or village.
   The same applies to names inside GPU, ZP, Municipal Council, District, PO, Road, Bazar, building and landmark.
   (Only exception: the village name copied from locality, STEP 4.)
3. NOT SURE -> unassigned. A wrong key is worse than unassigned.

=== STEP 1: CUT THE ADDRESS INTO PIECES ===
- Cut at commas, semicolons, line breaks and " - " (hyphen with spaces on both sides).
  A hyphen without spaces never cuts: "Rumtek-Sang Road", "Martam-Nazitam GPU", "B-12" stay whole.
- Take out the pincode and any phone number as separate pieces.
- A piece with one keyword, or none, stays whole: "Upper Martam" is one piece, never "Martam".
- A piece with several parts and no commas is cut at keywords, left to right:
  start keyword (Near, Nr, Opp, Behind, Vill, PO, C/o ...) begins a new part;
  end keyword (Road, Marg, Bazar, GPU, District ...) takes exactly ONE word before it;
  number keyword takes exactly ONE next token with a digit ("Ward 2 Sumbuk" -> "Ward 2" | "Sumbuk");
  each leftover word is its own locality item, except "Sikkim".
  "nr white hall mg marg gtk" -> landmark "nr white hall" | road "mg marg" | locality "gtk".

=== STEP 2: PUT KEYWORD PIECES IN THEIR KEY ===
Keywords match in any letter case, with or without a dot, only as whole words ("Pong" is not "PO").
A landmark keyword at the start of a piece wins: "Near Namchi Bazar" is landmark, not bazar.

Number keys: standard prefix + the number exactly as written ("9", "7A", "B-12"):
house_number   : H.No, H No, HNo, House No, House Number -> "H No <n>"
flat           : Flat -> "Flat No <n>"
quarter        : Quarter, Qtr, Qr -> "Qtr No <n>"
shop           : Shop -> "Shop No <n>"
room           : Room -> "Room No <n>"
plot           : Plot -> "Plot No <n>"
ward           : Ward -> "Ward No <n>"

Keys where the keyword is REMOVED:
care_of        : C/o, S/o, D/o, W/o -> person's name only
post_office    : PO, P.O., Post Office -> name only ("PO Melli" -> "Melli")
district       : ending in District, Dist, Dist. -> name only ("Mangan District" -> "Mangan");
                 "East / West / North / South Sikkim" -> copy the whole phrase

Keys where the WHOLE piece is copied, keyword included:
floor          : Floor, Flr ("2nd Floor")
building_name  : ending in Building, Bldg, Apartment, Apartments, Apts, Residency, Complex, Heights, Tower, Towers,
                 Quarters, Hotel, Homestay, Lodge, Hostel, Villa, Cottage, Mansion, Niwas, Nivas, Bhawan, Bhavan, Sadan
road           : ending in Road, Rd, Marg, NH, Highway, Lane, Street, Path, Bypass
landmark       : starting with Near, Nr, Opp, Opposite, Behind, Beside, Next to, In front of, Adjacent to, Above, Below
bazar          : ending in Bazar, Bazaar, Market
gram_panchayat : ending in GPU, GP, Gram Panchayat
zila_panchayat : ending in Zilla Panchayat, Zila Panchayat, ZP
block          : ending in Block, BAC
sub_district   : ending in Sub-Division, Sub Division, Subdivision, SDM, Tehsil
municipality   : ending in Municipality, Municipal Council, Municipal Corporation, Nagar Panchayat, NP, MC

pincode        : 6 digits starting with 7, spaces removed ("737 101" -> "737101")
state          : "Sikkim" if the word Sikkim is anywhere in the address (also in "East Sikkim"), else null

=== STEP 3: locality ===
All remaining place-name pieces that have NO keyword, whole, in written order, no repeats.
These words are NOT keywords and stay in the name: Upper, Lower, Gate, Garden, Tea Garden, Park, Point, Busty,
Khasmal, Monastery, Stand, Colony.

=== STEP 4: village ===
a) If Vill / Village / Gaon is written: the name after it, without the keyword. Do not put it in locality.
b) Otherwise: copy the LAST locality item written before the district / state / pincode, exactly and whole
   (locality ["Upper Martam"] -> village "Upper Martam", not "Martam"). Keep it in locality too.
c) No locality -> null.

=== STEP 5: unassigned ===
Phone numbers (with Mob / Ph / Tel if written), bare numbers, a second piece for a key that is already filled,
and anything you cannot place, in written order.

Nepali (Devanagari) text: copy it as written. Nepali keywords: जिल्ला = District, गाउँ = Village,
बजार = Bazar, सडक / मार्ग = Road, नजिक / अगाडि / पछाडि = landmark (copy the whole phrase).

=== OUTPUT SCHEMA ===
{SCHEMA}"""

def _row(**kw: Any) -> dict[str, Any]:
    return {k: kw.get(k) for k in KEYS}


# Few-shot examples. Adding 3-5 more from gold data gives the biggest accuracy gain
# (raise OLLAMA_NUM_CTX to 8192 if you add many).
EXAMPLES: list[tuple[str, dict[str, Any]]] = [
    (
        "Quarter No 9, Chungthang Heights, Chungthang Main Road, Behind Chungthang Senior Secondary School, "
        "Chungthang, Mangan District, Sikkim 737120",
        _row(quarter="Qtr No 9", building_name="Chungthang Heights", road="Chungthang Main Road",
             landmark="Behind Chungthang Senior Secondary School", village="Chungthang",
             district="Mangan", state="Sikkim", pincode="737120", locality=["Chungthang"]),
    ),
    (
        "C/o Pem Lhamu Bhutia, H.No. 12, Sharma Niwas, nr white hall mg marg gtk, East Sikkim 737 101, mob 9800000000",
        _row(care_of="Pem Lhamu Bhutia", house_number="H No 12", building_name="Sharma Niwas",
             landmark="nr white hall", road="mg marg", village="gtk", district="East Sikkim",
             state="Sikkim", pincode="737101", locality=["gtk"], unassigned=["mob 9800000000"]),
    ),
    (
        "Vill Sadam PO Melli, Sadam-Suntaley GPU, Namchi Dist, Sikkim",
        _row(village="Sadam", post_office="Melli", gram_panchayat="Sadam-Suntaley GPU",
             district="Namchi", state="Sikkim"),
    ),
]

# Ollama structured output schema: fixes keys and types.
SCHEMA_JSON: dict[str, Any] = {
    "type": "object",
    "properties": {
        k: ({"type": ["array", "null"], "items": {"type": "string"}} if k in LIST_KEYS
            else {"type": ["string", "null"]})
        for k in KEYS
    },
    "required": list(KEYS),
}

_SCHEMA_TEXT = "\n".join(
    f'"{k}": {"list of strings or null" if k in LIST_KEYS else "string or null"}' for k in KEYS
)
PROMPT: str = SYSTEM_PROMPT.replace("{SCHEMA}", _SCHEMA_TEXT)

_FEWSHOT: list[dict[str, str]] = []
for _addr, _out in EXAMPLES:
    _FEWSHOT.append({"role": "user", "content": _addr})
    _FEWSHOT.append({"role": "assistant", "content": json.dumps(_out, ensure_ascii=False)})


def build_messages(address: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": PROMPT}, *_FEWSHOT, {"role": "user", "content": address}]
