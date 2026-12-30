"""
Character vocabularies and index mappings for the CRNN OCR models.

Label indices are the alphabetical order of the label names; changing a name or adding a
class changes the model output layout (see training/train.py load_weights_tolerant).
"""

from __future__ import annotations

import unicodedata

# Javanese Unicode Script Map
JAWA_CHARS: dict[str, str] = {
    # Consonants (Nglegena)
    "\uA9B2": "ha", "\uA9A4": "na", "\uA995": "ca", "\uA9AB": "ra", "\uA98F": "ka",
    "\uA9A2": "da", "\uA9A0": "ta", "\uA9B1": "sa", "\uA9AE": "wa", "\uA9AD": "la",
    "\uA9A5": "pa", "\uA99D": "dha", "\uA997": "ja", "\uA9AA": "ya", "\uA99A": "nya",
    "\uA9A9": "ma", "\uA992": "ga", "\uA9A7": "ba", "\uA99B": "tha", "\uA994": "nga",
    # Additional Murda, Mahaprana, and Special Consonants
    "\uA990": "qa",            # Ka sasak (ꦐ)
    "\uA991": "ka_murda",      # (ꦑ)
    "\uA993": "ga_murda",      # (ꦓ)
    "\uA996": "ca_murda",      # (ꦖ)
    "\uA998": "ja_murda",      # (ꦘ)
    "\uA999": "ja_mahaprana",  # (ꦙ)
    "\uA99C": "tha_murda",     # (ꦜ)
    "\uA99E": "dha_murda",     # (ꦞ)
    "\uA99F": "na_murda",      # (ꦟ)
    "\uA9A1": "ta_murda",      # (ꦡ)
    "\uA9A3": "da_mahaprana",  # (ꦣ)
    "\uA9A6": "pa_murda",      # (ꦦ)
    "\uA9A8": "ba_murda",      # (ꦨ)
    "\uA9AC": "ra_agung",      # (ꦬ)
    "\uA9AF": "sa_murda",      # (ꦯ)
    "\uA9B0": "sa_mahaprana",  # (ꦰ)
    # Digits
    "\uA9D0": "angka_0", "\uA9D1": "angka_1", "\uA9D2": "angka_2", "\uA9D3": "angka_3",
    "\uA9D4": "angka_4", "\uA9D5": "angka_5", "\uA9D6": "angka_6", "\uA9D7": "angka_7",
    "\uA9D8": "angka_8", "\uA9D9": "angka_9",
    # Sandhangan (Vowels/Diacritics)
    "\uA9B6": "wulu",      # i (e.g. gi, ti, ri)
    "\uA9B8": "suku",      # u (e.g. tu, ru)
    "\uA9BA": "taling",    # é
    "\uA9BC": "pepet",     # ê
    "\uA9C0": "pangkon",   # killer (ends word consonant)
    "\uA981": "cecak",     # ng (final consonant)
    "\uA982": "layar",     # r (final consonant)
    "\uA983": "wignyan",   # h (final consonant)
    # New Sandhangan (Vowels/Medials/Modifiers)
    "\uA9B4": "tarung",        # o / long vowel modifier (ꦴ)
    "\uA9BE": "pengkal",       # medial y (ꦾ)
    "\uA9BF": "cakra",         # medial r (ꦿ)
    "\uA9BD": "cakra_keret",   # medial re (ꦽ)
    "\uA9B3": "cecak_telu",    # sound modifier (꦳)
    "\uA9BB": "dirga_mure",    # vowel sign ai (ꦻ)
    "\uA9B7": "wulu_melik",    # vowel sign i dirga (ꦷ)
    "\uA9B9": "suku_mendut",   # vowel sign u dirga (ꦹ)
    "\uA9B5": "tolong",        # vowel sign tolong (ꦵ)
    "\uA980": "panyangga",     # cecak muan (ꦀ)
    # Swara Vowels
    "\uA984": "swara_a",
    "\uA986": "swara_i",
    "\uA988": "swara_u",
    "\uA98C": "swara_e",
    "\uA98E": "swara_o",
    "\uA985": "swara_i_mahaprana", # (ꦅ)
    "\uA987": "swara_i_dirga",     # (ꦇ)
    "\uA989": "pa_cerek",          # (ꦉ)
    "\uA98A": "nga_lelet",         # (ꦊ)
    "\uA98B": "nga_lelet_raswadi", # (ꦋ)
    "\uA98D": "swara_ai",          # (ꦍ)
    # Javanese Punctuation
    "\uA9C1": "rerenggan_left",     # (꧁)
    "\uA9C2": "rerenggan_right",    # (꧂)
    "\uA9C3": "pada_andap",         # (꧃)
    "\uA9C4": "pada_madya",         # (꧄)
    "\uA9C5": "pada_luhur",         # (꧅)
    "\uA9C6": "pada_windu",         # (꧆)
    "\uA9C7": "pada_pangkat",       # Colon/number marker (꧇)
    "\uA9C8": "pada_lingsa",        # Comma (꧈)
    "\uA9C9": "pada_lungsi",        # Period (꧉)
    "\uA9CA": "pada_adeg",          # (꧊)
    "\uA9CB": "adeg_adeg",          # Paragraph start (꧋)
    "\uA9CC": "piseleh_left",       # (꧌)
    "\uA9CD": "piseleh_right",      # (꧍)
    "\uA9DE": "pada_tirta_tumetes", # (꧞)
    "\uA9DF": "pada_isen_isen",     # (꧟)
    "?": "tanda_tanya",         # Question mark
}

# Sundanese Unicode Script Map
SUNDA_CHARS: dict[str, str] = {
    # Swara (Vowels)
    "\u1B83": "swara_a", "\u1B84": "swara_i", "\u1B85": "swara_u", "\u1B86": "swara_e_accent",
    "\u1B87": "swara_o", "\u1B88": "swara_e", "\u1B89": "swara_eu",
    # Ngalagena (Consonants)
    "\u1B8A": "nga_ka", "\u1B8B": "nga_qa", "\u1B8C": "nga_ga", "\u1B8D": "nga_nga",
    "\u1B8E": "nga_ca", "\u1B8F": "nga_ja", "\u1B90": "nga_za", "\u1B91": "nga_nya",
    "\u1B92": "nga_ta", "\u1B93": "nga_da", "\u1B94": "nga_na", "\u1B95": "nga_pa",
    "\u1B96": "nga_fa", "\u1B97": "nga_va", "\u1B98": "nga_ba", "\u1B99": "nga_ma",
    "\u1B9A": "nga_ya", "\u1B9B": "nga_ra", "\u1B9C": "nga_la", "\u1B9D": "nga_wa",
    "\u1B9E": "nga_sa", "\u1B9F": "nga_xa", "\u1BA0": "nga_ha",
    "\u1BAE": "nga_kha", "\u1BAF": "nga_sya",
    # Digits
    "\u1BB0": "digit_0", "\u1BB1": "digit_1", "\u1BB2": "digit_2", "\u1BB3": "digit_3",
    "\u1BB4": "digit_4", "\u1BB5": "digit_5", "\u1BB6": "digit_6", "\u1BB7": "digit_7",
    "\u1BB8": "digit_8", "\u1BB9": "digit_9",
    # Rarangken (Vowel/Consonant signs)
    "\u1BA4": "rarangken_panghulu",    # i
    "\u1BA5": "rarangken_panyuku",     # u
    "\u1BA6": "rarangken_paneleng",    # é
    "\u1BA7": "rarangken_panolong",    # o
    "\u1BA8": "rarangken_pamepet",     # e
    "\u1BA9": "rarangken_paneuleung",  # eu
    "\u1B80": "rarangken_panyecek",    # ng
    "\u1B81": "rarangken_panglayar",   # r
    "\u1B82": "rarangken_pangwisad",   # h
    "\u1BA1": "rarangken_pamingkal",   # y
    "\u1BA2": "rarangken_panyakra",    # r
    "\u1BA3": "rarangken_panyiku",     # l
    "\u1BAC": "rarangken_pamintel",    # m
    "\u1BAD": "rarangken_papasangan",  # w
    "\u1BAA": "rarangken_paten",       # killer
    "\u1BBA": "avagraha",
    # Word space and Latin punctuation. Modern Sundanese-script text separates
    # words with spaces and uses Latin punctuation (NusaAksara real lines:
    # ~165 spaces and ~40 punctuation marks per 1000 characters). Without these
    # classes the OCR output can never equal the text in the image.
    " ": "space",
    ".": "punct_period",
    ",": "punct_comma",
    "-": "punct_hyphen",
    "?": "punct_question",
    "!": "punct_exclamation",
    "|": "punct_pipe",
    ":": "punct_colon",
    '"': "punct_quote",
    "(": "punct_paren_left",
    ")": "punct_paren_right",
}

# Balinese Unicode Script Map. Labels are the Unicode names. Characters that Unicode defines as a pair (taling
# tedung = taling + tedung) are two labels, because they are two separate strokes (see text_to_labels).
BALI_CHARS: dict[str, str] = {
    # Independent vowels (the long ones are these plus tedung)
    "\u1B05": "aksara_akara", "\u1B07": "aksara_ikara", "\u1B09": "aksara_ukara", "\u1B0B": "aksara_ra_repa",
    "\u1B0D": "aksara_la_lenga", "\u1B0F": "aksara_ekara", "\u1B10": "aksara_aikara", "\u1B11": "aksara_okara",
    # Consonants
    "\u1B13": "aksara_ka", "\u1B14": "aksara_ka_mahaprana", "\u1B15": "aksara_ga", "\u1B16": "aksara_ga_gora",
    "\u1B17": "aksara_nga", "\u1B18": "aksara_ca", "\u1B19": "aksara_ca_laca", "\u1B1A": "aksara_ja",
    "\u1B1B": "aksara_ja_jera", "\u1B1C": "aksara_nya", "\u1B1D": "aksara_ta_latik",
    "\u1B1E": "aksara_ta_murda_mahaprana", "\u1B1F": "aksara_da_murda_alpaprana",
    "\u1B20": "aksara_da_murda_mahaprana", "\u1B21": "aksara_na_rambat", "\u1B22": "aksara_ta",
    "\u1B23": "aksara_ta_tawa", "\u1B24": "aksara_da", "\u1B25": "aksara_da_madu", "\u1B26": "aksara_na",
    "\u1B27": "aksara_pa", "\u1B28": "aksara_pa_kapal", "\u1B29": "aksara_ba", "\u1B2A": "aksara_ba_kembang",
    "\u1B2B": "aksara_ma", "\u1B2C": "aksara_ya", "\u1B2D": "aksara_ra", "\u1B2E": "aksara_la",
    "\u1B2F": "aksara_wa", "\u1B30": "aksara_sa_saga", "\u1B31": "aksara_sa_sapa", "\u1B32": "aksara_sa",
    "\u1B33": "aksara_ha",
    # Vowel signs, and the adeg-adeg that removes the vowel or stacks the next letter
    "\u1B35": "tedung", "\u1B36": "ulu", "\u1B37": "ulu_sari", "\u1B38": "suku", "\u1B39": "suku_ilut",
    "\u1B3A": "ra_repa", "\u1B3C": "la_lenga", "\u1B3E": "taling", "\u1B3F": "taling_repa", "\u1B42": "pepet",
    "\u1B44": "adeg_adeg",
    # Finals
    "\u1B00": "ulu_ricem", "\u1B01": "ulu_candra", "\u1B02": "cecek", "\u1B03": "surang", "\u1B04": "bisah",
    # Digits
    "\u1B50": "digit_zero", "\u1B51": "digit_one", "\u1B52": "digit_two", "\u1B53": "digit_three",
    "\u1B54": "digit_four", "\u1B55": "digit_five", "\u1B56": "digit_six", "\u1B57": "digit_seven",
    "\u1B58": "digit_eight", "\u1B59": "digit_nine",
    # Punctuation
    "\u1B5A": "panti", "\u1B5B": "pamada", "\u1B5C": "windu", "\u1B5D": "carik_pamungkah",
    "\u1B5E": "carik_siki", "\u1B5F": "carik_pareren", "\u1B60": "pameneng",
}

# script -> its characters (see scripts.py for everything else about a script)
CHARS = {"jawa": JAWA_CHARS, "sunda": SUNDA_CHARS, "bali": BALI_CHARS}


class ScriptVocab:
    def __init__(self, script_type: str):
        self.script_type = script_type.lower()
        if self.script_type not in CHARS:
            raise ValueError(f"Unknown script: {script_type}")
        self.char_to_label = CHARS[self.script_type]

        self.label_to_char = {v: k for k, v in self.char_to_label.items()}

        # Sort labels alphabetically for deterministic indices
        self.labels = sorted(self.char_to_label.values())

        # Mappings (0 to N-1)
        self.label_to_idx = {label: i for i, label in enumerate(self.labels)}
        self.idx_to_label = {i: label for i, label in enumerate(self.labels)}

        self.num_classes = len(self.labels)

    def text_to_labels(self, text: str) -> list[str]:
        """Labels for every character of `text` the vocab knows, in Unicode order.

        Characters outside the vocab (e.g. spaces for Javanese, which has no
        space class) are skipped, so the result is exactly what a perfect model
        could emit for this image.
        """
        if self.script_type == "bali":
            text = unicodedata.normalize("NFD", text)
        return [self.char_to_label[ch] for ch in text if ch in self.char_to_label]

    def encode_string(self, text_list: list[str]) -> list[int]:
        """Convert a list of labels to a list of integer indices."""
        return [self.label_to_idx[lbl] for lbl in text_list]

    def decode_indices(self, indices: list[int]) -> list[str]:
        """Convert a list of integer indices to a list of labels."""
        return [self.idx_to_label[idx] for idx in indices if idx in self.idx_to_label]

    def decode_to_unicode(self, indices: list[int]) -> str:
        """Convert a list of integer indices to a combined Unicode string."""
        chars = []
        for idx in indices:
            if idx in self.idx_to_label:
                lbl = self.idx_to_label[idx]
                chars.append(self.label_to_char.get(lbl, lbl))
        return "".join(chars)
