//! Snowball (Porter2) English stemmer — the shared spec port behind the
//! opt-in `snowball` feature (Issue 1285, distilled from the Racine
//! retrieval-normalization paper, arXiv:2612.31336).
//!
//! Zero deps (crate law). Transcribed from the official Porter2 English
//! specification (snowballstem.org/algorithms/english/stemmer.html,
//! Snowball 3.1.0 text — fetched and followed line-by-line during authoring,
//! 2026-12-23). ASCII-only surface: consumers ASCII-lowercase upstream, and
//! the algorithm's region math operates on bytes.
//!
//! Consumers: riir-neuron-db's BM25 `SnowballTokenizer` lane (ndb Issue 656)
//! and riir-infer's text-normalization N3 rung (riir-infer Issue 1360) —
//! each re-exports this module under its own feature, replacing the two
//! leaf copies this hoist retires.

/// Exceptional R1 prefixes (spec: "If the word begins gener, commun,
/// arsen, past, univers, later, emerg, organ, inter, set R1 to be the
/// remainder of the word"). Order matters only for readability —
/// longest-first avoids a prefix shadowing a longer one.
const EXCEPTIONAL_R1_PREFIXES: &[&str] = &[
    "univers", "commun", "emerg", "organ", "inter", "later", "arsen", "gener", "past",
];

/// `exception1`: the spec's special-change words, checked at-limit (whole
/// word) BEFORE any stemming. Longest first is not required here — the
/// spec's table is exact-match.
const EXCEPTION1_CHANGES: &[(&str, &str)] = &[
    ("skis", "ski"),
    ("skies", "sky"),
    ("idly", "idl"),
    ("gently", "gentl"),
    ("ugly", "ugli"),
    ("early", "earli"),
    ("only", "onli"),
    ("singly", "singl"),
];

/// `exception1` invariant forms: returned unchanged.
const EXCEPTION1_INVARIANTS: &[&str] = &["sky", "news", "howe", "atlas", "cosmos", "bias", "andes"];

/// The spec's `double` group for step 1b's undoubling rule.
#[inline]
fn is_double(b: &[u8]) -> bool {
    b.len() >= 2
        && b[b.len() - 1] == b[b.len() - 2]
        && matches!(
            b[b.len() - 1],
            b'b' | b'd' | b'f' | b'g' | b'm' | b'n' | b'p' | b'r' | b't'
        )
}

#[inline]
fn is_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

/// The spec's short-syllable predicate: (a) non-vowel + vowel + non-vowel
/// (where the final non-vowel is not w/x/Y), or (b) vowel at the very
/// start followed by a non-vowel, or (c) the word "past".
fn ends_short_syllable(word: &[u8]) -> bool {
    let n = word.len();
    if word == b"past" {
        return true;
    }
    if n >= 3 {
        let c1 = word[n - 3];
        let c2 = word[n - 2];
        let c3 = word[n - 1];
        if !is_vowel(c1) && is_vowel(c2) && !is_vowel(c3) && !matches!(c3, b'w' | b'x' | b'Y') {
            return true;
        }
    }
    n == 2 && is_vowel(word[0]) && !is_vowel(word[1])
}

/// Prelude: remove initial ', set initial y (and y after a vowel) to Y.
fn prelude(word: &mut Vec<u8>) {
    if word.first() == Some(&b'\'') {
        word.remove(0);
    }
    if word.first() == Some(&b'y') {
        word[0] = b'Y';
    }
    let mut i = 1;
    while i < word.len() {
        if word[i] == b'y' && is_vowel(word[i - 1]) {
            word[i] = b'Y';
        }
        i += 1;
    }
}

/// mark_regions: R1/R2 per spec, honoring the exceptional prefixes.
fn mark_regions(word: &[u8]) -> (usize, usize) {
    let n = word.len();
    let mut r1 = n;
    for prefix in EXCEPTIONAL_R1_PREFIXES {
        if word.len() >= prefix.len() && word.starts_with(prefix.as_bytes()) {
            r1 = prefix.len();
            break;
        }
    }
    if r1 == n {
        // gopast v gopast non-v: region starts after the first
        // non-vowel that follows a vowel.
        let mut i = 0;
        while i < n && !is_vowel(word[i]) {
            i += 1;
        }
        while i < n && is_vowel(word[i]) {
            i += 1;
        }
        if i < n {
            r1 = i + 1;
        }
    }
    // R2: same rule applied inside the remainder after R1.
    let mut r2 = n;
    let mut i = r1;
    while i < n && !is_vowel(word[i]) {
        i += 1;
    }
    while i < n && is_vowel(word[i]) {
        i += 1;
    }
    if i < n {
        r2 = i + 1;
    }
    (r1, r2)
}

/// Step 0: remove the longest of ', 's, 's'.
fn step0(word: &mut Vec<u8>) {
    for suffix in ["'s'", "'s", "'"] {
        if word.ends_with(suffix.as_bytes()) {
            word.truncate(word.len() - suffix.len());
            return;
        }
    }
}

/// Step 1a per the spec's ordered table (sses → ss; ied/ies → i if more
/// than one letter precedes else ie; s deleted only if a vowel PRECEDES it
/// with something between (not immediately before); us/ss do nothing).
fn step1a(word: &mut Vec<u8>) {
    let n = word.len();
    if word.ends_with(b"sses") {
        word.truncate(n - 2);
        return;
    }
    if word.ends_with(b"ied") || word.ends_with(b"ies") {
        // i+ if preceded by more than one letter, else ie.
        if n > 4 {
            word.truncate(n - 2);
        } else {
            word.truncate(n - 1);
        }
        return;
    }
    if word.ends_with(b"us") || word.ends_with(b"ss") {
        return;
    }
    if word.ends_with(b"s") {
        // delete if the preceding word part contains a vowel not
        // immediately before the s.
        let stem = &word[..n - 1];
        if stem.len() >= 2 && stem[..stem.len() - 1].iter().any(|b| is_vowel(*b)) {
            word.truncate(n - 1);
        }
    }
}

/// Step 1b per spec (eed/eedly → ee in R1, with the proc/exc/succ
/// at-limit exception; ed/edly/ingly/ing deleted after a vowel with the
/// dying→die family and the inn/out/cann/herr/earr/even at-limit guards;
/// then at/bl/iz +e, undouble (not after exactly a/e/o), short word +e).
fn step1b(word: &mut Vec<u8>, r1: usize) {
    let n = word.len();
    if word.ends_with(b"eed") || word.ends_with(b"eedly") {
        let sl = if word.ends_with(b"eedly") { 5 } else { 3 };
        let stem_len = n - sl;
        // proc/exc/succ at-limit exception: proceed/exceed/succeed keep
        // the full form.
        let stem = &word[..stem_len];
        if matches!(stem, b"proc" | b"exc" | b"succ") {
            return;
        }
        if stem_len >= r1 {
            word.truncate(stem_len);
            word.extend_from_slice(b"ee");
        }
        return;
    }
    // Suffix strip lengths. eedly and ingly are distinct suffixes with
    // the same strip length — one arm names both (the earlier separate
    // arms tripped clippy's if_same_then_else on shape).
    let strip_len = if word.ends_with(b"eedly") || word.ends_with(b"ingly") {
        Some(5)
    } else if word.ends_with(b"edly") {
        Some(4)
    } else if word.ends_with(b"ed") {
        Some(2)
    } else if word.ends_with(b"ing") {
        Some(3)
    } else {
        None
    };
    let Some(strip_len) = strip_len else {
        return;
    };
    let stem_len = n - strip_len;
    let stem = &word[..stem_len];
    // dying→die family: stem is exactly a non-vowel followed by y (the
    // -ing/-ingly paths; the spec's `y` (test(non-v atlimit) ] <-'ie')
    // arm). Applies to ing and ingly alike — the suffix just strips
    // longer.
    if matches!(strip_len, 3 | 5) && stem.len() == 2 && stem[1] == b'y' && !is_vowel(stem[0]) {
        // spec: replace y and ing/ingly with ie — the y goes too
        // (dying → d + ie = die).
        word.truncate(stem_len - 1);
        word.push(b'i');
        word.push(b'e');
        return;
    }
    // inn/out/cann/herr/earr/even at-limit: leave alone (skip the
    // deletion, but still run step 1c afterwards).
    if matches!(
        stem,
        b"inn" | b"out" | b"cann" | b"herr" | b"earr" | b"even"
    ) {
        return;
    }
    // delete if the preceding word part contains a vowel.
    if !stem.iter().any(|b| is_vowel(*b)) {
        return;
    }
    word.truncate(stem_len);
    // Post-deletion follow-ups.
    if word.ends_with(b"at") || word.ends_with(b"bl") || word.ends_with(b"iz") {
        word.push(b'e');
    } else if is_double(word) {
        // undouble only when not preceded by exactly a, e, or o
        // (Snowball 3.0.0 rule — add/egg/off keep their doubles).
        let n = word.len();
        if !(n == 3 && matches!(word[0], b'a' | b'e' | b'o')) {
            word.pop();
        }
    } else {
        // short word → +e (R1 recompute: the spec's `atmark p1` uses the
        // pre-step regions; R1 null ⇔ the word never crossed region
        // start. Recomputing R1 on the truncated form is the faithful
        // spelling of `atmark p1` when p1 == the (new) limit.)
        let (r1_new, _) = mark_regions(word);
        if r1_new >= word.len() && ends_short_syllable(word) {
            word.push(b'e');
        }
    }
}

/// Step 1c: replace suffix y/Y with i if preceded by a non-vowel which is
/// not the first letter.
fn step1c(word: &mut [u8]) {
    let n = word.len();
    if n >= 2 && matches!(word[n - 1], b'y' | b'Y') {
        let prev = word[n - 2];
        if !is_vowel(prev) && n - 2 != 0 {
            word[n - 1] = b'i';
        }
    }
}

/// Step 2: longest-match suffix replacement in R1 (ordered longest-first
/// per the spec's among semantics; replacement only if in R1).
fn step2(word: &mut Vec<u8>, r1: usize) {
    const ORDERED: &[(&str, &str)] = &[
        ("izational", "ize"),
        ("ational", "ate"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("iveness", "ive"),
        ("tional", "tion"),
        ("biliti", "ble"),
        ("lessli", "less"),
        ("entli", "ent"),
        ("ization", "ize"),
        ("ation", "ate"),
        ("alism", "al"),
        ("aliti", "al"),
        ("ousli", "ous"),
        ("iviti", "ive"),
        ("fulli", "ful"),
        ("ogist", "og"),
        ("enci", "ence"),
        ("anci", "ance"),
        ("izer", "ize"),
        ("abli", "able"),
        ("bli", "ble"),
        ("ator", "ate"),
        ("alli", "al"),
        ("ogi", "og"), // only when preceded by l (guarded below)
        ("li", ""),    // only after a valid li-ending (guarded below)
    ];
    for (suffix, replacement) in ORDERED {
        if let Some(stem) = word.strip_suffix(suffix.as_bytes()) {
            if stem.len() >= r1 {
                match *suffix {
                    "ogi" => {
                        // spec: 'ogi' -> 'og' if preceded by l — the
                        // suffix ogi is replaced by og; the preceding
                        // 'l' is the guard, it stays (geologi → geol+og).
                        if stem.ends_with(b"l") {
                            let mut next = stem.to_vec();
                            next.extend_from_slice(b"og");
                            *word = next;
                        }
                    }
                    "li" => {
                        let valid = stem
                            .last()
                            .map(|c| {
                                matches!(
                                    c,
                                    b'c' | b'd'
                                        | b'e'
                                        | b'g'
                                        | b'h'
                                        | b'k'
                                        | b'm'
                                        | b'n'
                                        | b'r'
                                        | b't'
                                )
                            })
                            .unwrap_or(false);
                        if valid {
                            word.truncate(stem.len());
                        }
                    }
                    _ => {
                        let mut next = stem.to_vec();
                        next.extend_from_slice(replacement.as_bytes());
                        *word = next;
                    }
                }
            }
            return;
        }
    }
}

/// Step 3: longest-match suffix replacement in R1 (ative in R2).
fn step3(word: &mut Vec<u8>, r1: usize, r2: usize) {
    const ORDERED: &[(&str, &str)] = &[
        ("ational", "ate"),
        ("tional", "tion"),
        ("alize", "al"),
        ("icate", "ic"),
        ("iciti", "ic"),
        ("ical", "ic"),
        ("ness", ""),
        ("ful", ""),
        ("ative", ""),
    ];
    for (suffix, replacement) in ORDERED {
        if let Some(stem) = word.strip_suffix(suffix.as_bytes()) {
            if *suffix == "ative" {
                if stem.len() >= r2 {
                    word.truncate(stem.len());
                }
            } else if stem.len() >= r1 {
                let mut next = stem.to_vec();
                next.extend_from_slice(replacement.as_bytes());
                *word = next;
            }
            return;
        }
    }
}

/// Step 4: strip the suffix list in R2; ion only after s/t, in R2.
fn step4(word: &mut Vec<u8>, r2: usize) {
    // Longest-first per the spec's among semantics.
    const LIST: &[&str] = &[
        "ement", "ably", "ibly", "ance", "ence", "able", "ible", "ant", "ment", "ent", "ism",
        "ate", "iti", "ous", "ive", "ize", "al", "er", "ic",
    ];
    for suffix in LIST {
        if let Some(stem) = word.strip_suffix(suffix.as_bytes()) {
            if stem.len() >= r2 {
                word.truncate(stem.len());
            }
            return;
        }
    }
    if let Some(stem) = word.strip_suffix(b"ion")
        && stem.len() >= r2
        && matches!(stem.last(), Some(b's') | Some(b't'))
    {
        word.truncate(stem.len());
    }
}

/// Step 5: e and l cleanup.
fn step5(word: &mut Vec<u8>, r1: usize, r2: usize) {
    if word.last() == Some(&b'e') {
        let stem_len = word.len() - 1;
        if stem_len >= r2 || (stem_len >= r1 && !ends_short_syllable(&word[..stem_len])) {
            word.truncate(stem_len);
        }
    } else if word.last() == Some(&b'l') {
        let stem_len = word.len() - 1;
        if stem_len >= r2 && stem_len >= 1 && word[stem_len - 1] == b'l' {
            word.truncate(stem_len);
        }
    }
}

/// The Porter2 English stemmer entry point. Input must already be
/// lowercase ASCII (consumers guarantee this); strings
/// of length ≤ 2 pass through untouched (spec: hop 3 guard ≙ length ≤ 2
/// after the 1-char prelude possibilities).
pub fn stem(word: &str) -> String {
    // exception1 runs on the RAW word before anything else (spec: the
    // stem is `exception1 or not hop 3 or ...`).
    if let Some((_, to)) = EXCEPTION1_CHANGES.iter().find(|(from, _)| *from == word) {
        return (*to).to_string();
    }
    if EXCEPTION1_INVARIANTS.contains(&word) {
        return word.to_string();
    }
    let mut bytes = word.as_bytes().to_vec();
    // spec: `not hop 3` — words of length < 3 pass through.
    if bytes.len() < 3 {
        return word.to_string();
    }
    prelude(&mut bytes);
    let (r1, r2) = mark_regions(&bytes);

    step0(&mut bytes);
    step1a(&mut bytes);
    // Regions are NOT recomputed mid-algorithm in the Snowball reference
    // (p1/p2 are set once by mark_regions). Steps test against the
    // original marks.
    step1b(&mut bytes, r1);
    step1c(&mut bytes);
    step2(&mut bytes, r1);
    step3(&mut bytes, r1, r2);
    step4(&mut bytes, r2);
    step5(&mut bytes, r1, r2);

    // Postlude: remaining Y back to y.
    for b in bytes.iter_mut() {
        if *b == b'Y' {
            *b = b'y';
        }
    }
    String::from_utf8(bytes).expect("ASCII transform")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn official_sample_slice() {
        // Pairs transcribed from the official Porter2 output (voc.txt /
        // output.txt on snowballstem.org — the fetch during authoring
        // carried the sample table; these rows cover every step).
        let cases = [
            // Step 0/1a plurals
            ("gaps", "gap"),
            ("kiwis", "kiwi"),
            ("gas", "gas"),
            ("this", "this"),
            ("gas", "gas"),
            ("ties", "tie"),
            ("cries", "cri"),
            ("ponies", "poni"),
            ("caresses", "caress"),
            ("cats", "cat"),
            // eed family + exceptions
            ("agreed", "agre"),
            ("feed", "feed"),
            ("proceed", "proceed"),
            ("exceed", "exceed"),
            ("succeed", "succeed"),
            ("plastered", "plaster"),
            ("bled", "bled"),
            ("motoring", "motor"),
            ("sing", "sing"),
            ("conflated", "conflat"),
            ("troubled", "troubl"),
            ("sized", "size"),
            ("hopping", "hop"),
            ("tanned", "tan"),
            ("falling", "fall"),
            ("hissing", "hiss"),
            ("fizzed", "fizz"),
            ("failing", "fail"),
            ("filing", "file"),
            ("add", "add"),
            ("egg", "egg"),
            ("off", "off"),
            // 1c
            ("happy", "happi"),
            ("cry", "cri"),
            ("by", "by"),
            ("say", "say"),
            // 1b ing-exception family: the at-limit guards stay whole
            // (spec: "inning, outing, canning, herring, earring, evening
            // — which one does not wish to be stemmed to in, out, can,
            // her, ear, even"), while the non-vowel+y arm dies→die.
            ("dying", "die"),
            ("lying", "lie"),
            ("tying", "tie"),
            ("vying", "vie"),
            ("inning", "inning"),
            ("outing", "outing"),
            ("canning", "canning"),
            ("herring", "herring"),
            ("earring", "earring"),
            ("evening", "evening"),
            // exception1
            ("skis", "ski"),
            ("skies", "sky"),
            ("sky", "sky"),
            ("news", "news"),
            ("howe", "howe"),
            ("atlas", "atlas"),
            ("cosmos", "cosmos"),
            ("bias", "bias"),
            ("andes", "andes"),
            ("idly", "idl"),
            ("gently", "gentl"),
            ("ugly", "ugli"),
            ("early", "earli"),
            ("only", "onli"),
            ("singly", "singl"),
            // exceptional R1 prefixes
            ("generate", "generat"),
            ("general", "general"),
            ("generous", "generous"),
            ("generously", "generous"),
            ("communication", "communic"),
            ("communism", "communism"),
            ("community", "communiti"),
            ("arsenic", "arsenic"),
            ("arsenal", "arsenal"),
            ("past", "past"),
            ("pasted", "past"),
            ("pasting", "past"),
            ("universal", "universal"),
            ("universe", "univers"),
            ("university", "universiti"),
            ("later", "later"),
            ("lateral", "lateral"),
            ("emerge", "emerg"),
            ("emergency", "emergenc"),
            ("emerging", "emerg"),
            ("organ", "organ"),
            ("organic", "organic"),
            // 3.0.0 explicitly de-conflated the organ family — organize
            // does NOT stem to organ.
            ("organize", "organiz"),
            ("internal", "internal"),
            ("international", "internat"),
            // step 2/3/4 classes
            ("relational", "relat"),
            ("conditional", "condit"),
            ("rational", "ration"),
            ("valenci", "valenc"),
            ("hesitanci", "hesit"),
            ("digitizer", "digit"),
            ("conformabli", "conform"),
            ("radicalli", "radic"),
            ("differentli", "differ"),
            ("vileli", "vile"),
            ("analogousli", "analog"),
            ("vietnamization", "vietnam"),
            ("predication", "predic"),
            ("operator", "oper"),
            ("feudalism", "feudal"),
            ("decisiveness", "decis"),
            ("hopefulness", "hope"),
            ("callousness", "callous"),
            ("formaliti", "formal"),
            ("sensitiviti", "sensit"),
            ("sensibiliti", "sensibl"),
            ("triplicate", "triplic"),
            ("formative", "format"),
            ("formalize", "formal"),
            ("electriciti", "electr"),
            ("electrical", "electr"),
            ("hopeful", "hope"),
            ("goodness", "good"),
            ("revival", "reviv"),
            ("allowance", "allow"),
            ("inference", "infer"),
            ("airliner", "airlin"),
            ("gyroscopic", "gyroscop"),
            ("adjustable", "adjust"),
            ("defensible", "defens"),
            ("irritant", "irrit"),
            ("replacement", "replac"),
            ("adjustment", "adjust"),
            ("dependent", "depend"),
            ("adoption", "adopt"),
            ("activ", "activ"),
            ("angulariti", "angular"),
            ("homologous", "homolog"),
            ("effective", "effect"),
            ("bowdlerize", "bowdler"),
            // step 5
            ("probate", "probat"),
            ("rate", "rate"),
            ("cease", "ceas"),
            ("controll", "control"),
            ("roll", "roll"),
            // 3.0.0 additions
            // 3.0.0: -ogist → -og conflate geologist with geology.
            ("geologist", "geolog"),
            ("geology", "geolog"),
        ];
        for (input, expected) in cases {
            assert_eq!(stem(input), expected, "input {input:?}");
        }
    }

    #[test]
    fn short_words_pass_through() {
        assert_eq!(stem("a"), "a");
        assert_eq!(stem("an"), "an");
        assert_eq!(stem("be"), "be");
        assert_eq!(stem("by"), "by");
        assert_eq!(stem("do"), "do");
    }

    #[test]
    fn determinism() {
        let a = stem("retrieval");
        let b = stem("retrieval");
        assert_eq!(a, b);
    }

    #[test]
    fn retrieval_families_collapse() {
        // The property the BM25 lane wants: morphological variants share
        // one stem (Racine's match-recall motivation).
        assert_eq!(stem("retrieve"), stem("retrieval"));
        assert_eq!(stem("indexed"), stem("indexing"));
        assert_eq!(stem("queries"), stem("query"));
    }
}
