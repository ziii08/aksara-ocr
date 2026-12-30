# Writing rules used by the OCR

`aksara_ocr/orthography.py` encodes the structure of a written cluster, following the Unicode
Standard's description of the Javanese, Sundanese and Balinese scripts:

    Javanese   base  [cecak telu]  [pengkal] [cakra | keret]  [vowel sign(s)]  [final]  [pangkon]
    Sundanese  base  [medial(s)]  [vowel sign | pamaéh]  [final]
    Balinese   base  [rerekan]  [taling]  [ulu | pepet ..]  [suku | ra repa ..]  [tedung]  [final]
               base  [adeg-adeg]

A *base* is a consonant (with the inherent vowel a) or an independent vowel (aksara swara).
A Javanese pangkon followed by a consonant makes that consonant a pasangan; the pasangan starts a
cluster of its own and takes its own sandhangan. The Balinese adeg-adeg does the same.

Balinese fonts draw a dotted circle for marks in any other order than the one above, and some texts that look
the same can be encoded in two ways (ᬓᭀ as one or two characters, ᬓ᭄ᬮᭂ and ᬓᬼ). `spell("bali", text)` gives
one spelling: marks in order, NFC, gantungan la + pepet as la lenga. Labels, readings and scores all use it.

## Sequences that cannot be written (`check`)

| Rule | Example | Why |
|---|---|---|
| `mark_without_letter` | ꦶ at the start, after a space, a digit or a pangkon | a sandhangan/rarangken belongs to a letter |
| `two_vowel_signs` | ꦏꦶꦸ, ᮊᮤᮥ | one vowel per syllable; allowed Jawa pairs: taling+tarung (o), dirga mure+tarung (au), pepet+tarung (eu) |
| `repeated_mark` | ꦏꦁꦁ, ꦏꦺꦴꦴ | the same mark twice is drawn on top of itself |
| `two_finals` | ꦏꦁꦃ, ᮊᮀᮂ | one final consonant (cecak/layar/wignyan, panyecek/panglayar/pangwisad) |
| `pangkon_after_vowel` | ꦏꦶ꧀ | the pangkon removes a vowel that is not there |
| `pamaaeh_with_vowel_or_final` | ᮊᮤ᮪, ᮞ᮪ᮂ | the same for the Sundanese pamaéh |
| `mark_on_independent_vowel` | ꦄꦶ, ᮃᮤ | an aksara swara already is the vowel |
| `cakra_and_keret`, `vowel_sign_after_keret` | ꦏꦿꦽ, ꦏꦽꦸ | keret already writes "rê" |
| `adeg_adeg_after_vowel` | ᬓᬶ᭄ | the same as `pangkon_after_vowel` for the Balinese adeg-adeg |
| `cecak_telu_not_on_consonant` | ꦄ꦳ | cecak telu modifies a consonant |

Every one of these makes a font draw a dotted circle (◌), so neither a correct transcription nor a
correct reading contains them. Measured on NusaAksara: 3 of 809 Javanese transcriptions (typos such
as a doubled pepet) and 0 of 823 Sundanese break a rule, while the V2.5 models' greedy readings broke
one in 31 and 5 lines.

## Where the rules are used

1. **Decoding** (`aksara_ocr/decode.py`, on by default). When the greedy reading breaks a rule, a CTC
   prefix beam search finds the most probable reading under the model's own probabilities among
   readings that keep every rule. Valid readings are never changed. NusaAksara: Jawa 91.02 → 91.07%
   chars (95% interval +0.01..+0.11 points), Sunda 95.84 → 95.85%; all outputs writable.
2. **Training data** (`training/generate_sequence.py`, `tools/lint_labels.py`). Corpus lines, scanned
   line transcriptions and random syllables that break a rule are skipped: about 1% of the Javanese
   Wikisource text and 0.8% of the scan transcriptions had typos such as ꦁꦁ, and the Sundanese
   syllable generator used to put a pamaéh after a vowel (7.5% of its lines).
3. **Canonical order** (`canonical_order`): the same visible cluster typed in a different mark order
   is normalised to encoding order (tarung after taling, medials before vowels, finals last).

What the rules do not do: they do not pick between two valid spellings (ꦝ/ꦣ, ꦶ/ꦼ). That is the
model's job, helped by data; a dictionary would "correct" rare but real words and names, which is
why the old app's dictionary correction was switched off.
