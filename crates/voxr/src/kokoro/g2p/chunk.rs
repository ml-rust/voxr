//! Text splitting and phoneme-budget chunking, ported from reference
//! Kokoro's `KPipeline.en_tokenize` / `KPipeline.waterfall_last` (misaki
//! 0.9.4, `kokoro` 0.9.4, Apache-2.0).
//!
//! A chunk holds at most 510 phoneme characters — the model's context
//! budget after the BOS/EOS pair reference Kokoro reserves. When a
//! sentence run would cross that budget, [`en_tokenize`] cuts at the last
//! sentence-ending punctuation it can find (then `:;`, then `,—`), so long
//! scripts split at the same boundaries the reference pipeline does.

use crate::g2p::misaki::MToken;

/// One chunk `KPipeline.en_tokenize` yields: source text and the phoneme
/// string built from its tokens, both trimmed.
#[derive(Debug, Clone, PartialEq)]
pub struct TextChunk {
    /// Original text this chunk covers.
    pub graphemes: String,
    /// Phoneme string for this chunk (whitespace collapsed to single
    /// spaces, as reference Kokoro's `tokens_to_ps` does).
    pub phonemes: String,
}

/// Splits `text` on runs of `\n`, matching reference Kokoro's default
/// `split_pattern = r'\n+'` applied to `text.strip()`. Segments that are
/// empty after trimming are dropped by the caller, not here — filtering
/// happens once, in [`super::KokoroG2p::chunks`], mirroring
/// `KPipeline.__call__`'s `if not graphemes.strip(): continue`.
pub(crate) fn split_segments(text: &str) -> Vec<&str> {
    text.trim().split('\n').collect()
}

/// `KPipeline.tokens_to_ps`: phonemes joined, a whitespace-bearing token's
/// gap collapsed to one space, then trimmed.
fn tokens_to_ps(tokens: &[MToken]) -> String {
    let mut out = String::new();
    for t in tokens {
        out.push_str(t.phonemes.as_deref().unwrap_or(""));
        if !t.whitespace.is_empty() {
            out.push(' ');
        }
    }
    out.trim().to_string()
}

/// `KPipeline.tokens_to_text`: source text and whitespace joined, trimmed.
fn tokens_to_text(tokens: &[MToken]) -> String {
    let mut out = String::new();
    for t in tokens {
        out.push_str(&t.text);
        out.push_str(&t.whitespace);
    }
    out.trim().to_string()
}

/// `true` when `phonemes` is exactly one of `candidates`' characters —
/// `KPipeline.waterfall_last`'s `t.phonemes in set(w)` test. A punctuation
/// token's phonemes is that single character; a resolved word's phonemes
/// never matches.
fn phonemes_is_one_of(phonemes: &Option<String>, candidates: &str) -> bool {
    let Some(p) = phonemes.as_deref() else {
        return false;
    };
    let mut chars = p.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => candidates.contains(c),
        _ => false,
    }
}

/// Model context budget after the reserved BOS/EOS pair.
pub(crate) const MAX_PHONEMES_BATCH: usize = 510;
/// Minimum phoneme count before cutting a streaming chunk at sentence punctuation.
pub(crate) const STREAM_MIN_PHONEMES: usize = 80;
/// Maximum phoneme budget for one streaming chunk.
pub(crate) const STREAM_MAX_PHONEMES: usize = 150;

/// Sentence-ending punctuation marks used for chunk cuts.
const SENTENCE_ENDS: &str = "!.?…";
/// Closing marks kept with the preceding sentence-ending punctuation.
const BUMPS: &str = ")”";
/// Preference order for budget-overflow cuts in [`waterfall_last`].
const WATERFALL: [&str; 3] = [SENTENCE_ENDS, ":;", ",—"];

/// `KPipeline.waterfall_last`: the split point nearest the end of `tokens`
/// that (a) sits right after a sentence-ending mark, colon/semicolon, or
/// comma/dash, in that preference order, and (b) leaves the resulting
/// chunk within `max_phonemes`. Falls back to the whole slice when no
/// waterfall level fits.
fn waterfall_last(tokens: &[MToken], next_count: usize, max_phonemes: usize) -> usize {
    for level in WATERFALL {
        let Some(mut z) = tokens
            .iter()
            .enumerate()
            .rev()
            .find(|(_, t)| phonemes_is_one_of(&t.phonemes, level))
            .map(|(i, _)| i + 1)
        else {
            continue;
        };
        if z < tokens.len() && phonemes_is_one_of(&tokens[z].phonemes, BUMPS) {
            z += 1;
        }
        let head_len = tokens_to_ps(&tokens[..z]).chars().count();
        if next_count.saturating_sub(head_len) <= max_phonemes {
            return z;
        }
    }
    tokens.len()
}

/// Flushes the leading chunk when adding `ps` would exceed `max_phonemes`.
/// Returns `true` when `run` is empty after the cut so leading whitespace on
/// the next token is trimmed.
fn flush_overflow(
    run: &mut Vec<MToken>,
    out: &mut Vec<TextChunk>,
    pcount: &mut usize,
    ps: &str,
    max_phonemes: usize,
) -> bool {
    let next_pcount = *pcount + ps.trim_end().chars().count();
    if next_pcount <= max_phonemes {
        return false;
    }
    let z = waterfall_last(run, next_pcount, max_phonemes);
    out.push(TextChunk {
        graphemes: tokens_to_text(&run[..z]),
        phonemes: tokens_to_ps(&run[..z]),
    });
    *run = run.split_off(z);
    *pcount = tokens_to_ps(run).chars().count();
    run.is_empty()
}

/// Character count contributed by `ps` and its collapsed trailing space.
fn next_ps_len(ps: &str, has_ws: bool, trim_start: bool) -> usize {
    if trim_start {
        let trimmed = ps.trim_start();
        if trimmed.is_empty() {
            0
        } else {
            trimmed.chars().count() + usize::from(has_ws)
        }
    } else {
        ps.chars().count() + usize::from(has_ws)
    }
}

/// `KPipeline.en_tokenize`: cuts `tokens` into chunks of at most
/// [`MAX_PHONEMES_BATCH`] phoneme characters, one call to [`waterfall_last`]
/// per cut. `tokens` carry `phonemes: None` for a word the G2P step left
/// unresolved; reference Kokoro treats that the same as an empty phoneme
/// string here, and so does this port.
pub(crate) fn en_tokenize(tokens: Vec<MToken>) -> Vec<TextChunk> {
    en_tokenize_with_budget(tokens, MAX_PHONEMES_BATCH)
}

/// Cuts `tokens` into chunks of at most `max_phonemes` phoneme characters,
/// using [`waterfall_last`] at each cut.
pub(crate) fn en_tokenize_with_budget(tokens: Vec<MToken>, max_phonemes: usize) -> Vec<TextChunk> {
    let mut out = Vec::new();
    let mut run: Vec<MToken> = Vec::new();
    let mut pcount: usize = 0;
    for t in tokens {
        let ps = t.phonemes.as_deref().unwrap_or("");
        let has_ws = !t.whitespace.is_empty();
        let trim_start = flush_overflow(&mut run, &mut out, &mut pcount, ps, max_phonemes);
        pcount += next_ps_len(ps, has_ws, trim_start);
        run.push(t);
    }
    if !run.is_empty() {
        out.push(TextChunk {
            graphemes: tokens_to_text(&run),
            phonemes: tokens_to_ps(&run),
        });
    }
    out
}

/// Cuts `tokens` into smaller chunks for low-latency streaming.
///
/// Emits at a sentence-ending mark (`!.?…`) once the current run holds at
/// least `min_phonemes` phoneme characters, keeping an immediately following
/// closing `)”` with the sentence. When adding the next token would cross
/// `max_phonemes`, cuts via [`waterfall_last`] with `max_phonemes`.
pub(crate) fn en_tokenize_stream(
    tokens: Vec<MToken>,
    min_phonemes: usize,
    max_phonemes: usize,
) -> Vec<TextChunk> {
    let mut out = Vec::new();
    let mut run: Vec<MToken> = Vec::new();
    let mut pcount: usize = 0;
    let mut iter = tokens.into_iter().peekable();

    while let Some(t) = iter.next() {
        let ps = t.phonemes.as_deref().unwrap_or("");
        let has_ws = !t.whitespace.is_empty();
        let trim_start = flush_overflow(&mut run, &mut out, &mut pcount, ps, max_phonemes);
        let is_sentence_end = phonemes_is_one_of(&t.phonemes, SENTENCE_ENDS);
        let is_bump = phonemes_is_one_of(&t.phonemes, BUMPS);
        pcount += next_ps_len(ps, has_ws, trim_start);
        run.push(t);

        let next_is_bump = iter
            .peek()
            .is_some_and(|next| phonemes_is_one_of(&next.phonemes, BUMPS));
        let ends_after_bump = is_bump
            && run.len() >= 2
            && phonemes_is_one_of(&run[run.len() - 2].phonemes, SENTENCE_ENDS);
        if pcount >= min_phonemes && ((is_sentence_end && !next_is_bump) || ends_after_bump) {
            out.push(TextChunk {
                graphemes: tokens_to_text(&run),
                phonemes: tokens_to_ps(&run),
            });
            run.clear();
            pcount = 0;
        }
    }
    if !run.is_empty() {
        out.push(TextChunk {
            graphemes: tokens_to_text(&run),
            phonemes: tokens_to_ps(&run),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(text: &str, ws: &str, ps: Option<&str>) -> MToken {
        let mut t = MToken::new(text, "NN", ws);
        t.phonemes = ps.map(str::to_string);
        t
    }

    #[test]
    fn split_segments_drops_blank_runs() {
        assert_eq!(split_segments("a\n\nb"), vec!["a", "", "b"]);
        assert_eq!(split_segments("  a\nb  "), vec!["a", "b"]);
    }

    #[test]
    fn single_short_sentence_is_one_chunk() {
        let tokens = vec![tok("Hi", "", Some("hˈI")), tok(".", "", Some("."))];
        let chunks = en_tokenize(tokens);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].graphemes, "Hi.");
        assert_eq!(chunks[0].phonemes, "hˈI.");
    }

    #[test]
    fn unresolved_word_reads_as_empty_phonemes() {
        let tokens = vec![tok("word", "", None)];
        let chunks = en_tokenize(tokens);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].phonemes, "");
    }

    #[test]
    fn long_run_splits_at_sentence_boundary() {
        // Two "sentences" of 300 phoneme characters each, joined by a
        // period token, cross the 510 budget only once both are queued;
        // the cut lands right after the period.
        let tokens = vec![
            tok("a", " ", Some(&"x".repeat(300))),
            tok(".", " ", Some(".")),
            tok("b", "", Some(&"y".repeat(300))),
        ];
        let chunks = en_tokenize(tokens);
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].phonemes.ends_with('.'));
        assert_eq!(chunks[1].phonemes, "y".repeat(300));
    }

    #[test]
    fn no_waterfall_boundary_falls_back_to_whole_run() {
        // A single token already over budget, queued before any other
        // token exists: waterfall_last has nothing to cut at, so it
        // reports a zero-length head — an empty leading chunk, exactly as
        // reference Kokoro's generator does before its caller drops any
        // chunk with an empty phoneme string. The token itself then forms
        // its own (over-budget) chunk.
        let tokens = vec![tok("word", "", Some(&"x".repeat(600)))];
        let chunks = en_tokenize(tokens);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].phonemes, "");
        assert_eq!(chunks[1].phonemes.chars().count(), 600);
    }

    #[test]
    fn stream_chunks_split_two_sentences_within_budget() {
        let tokens = vec![
            tok("first", " ", Some(&"a".repeat(90))),
            tok(".", " ", Some(".")),
            tok("second", " ", Some(&"b".repeat(95))),
            tok(".", "", Some(".")),
        ];
        let chunks = en_tokenize_stream(tokens, STREAM_MIN_PHONEMES, STREAM_MAX_PHONEMES);
        assert_eq!(chunks.len(), 2);
        for chunk in &chunks {
            let len = chunk.phonemes.chars().count();
            assert!(
                (STREAM_MIN_PHONEMES..=STREAM_MAX_PHONEMES).contains(&len),
                "chunk length {len} outside [{STREAM_MIN_PHONEMES}, {STREAM_MAX_PHONEMES}]"
            );
            assert!(chunk.phonemes.ends_with('.'));
        }
    }

    #[test]
    fn stream_chunks_keep_closing_paren_with_sentence() {
        let tokens = vec![
            tok("first", " ", Some(&"a".repeat(88))),
            tok(".", "", Some(".")),
            tok(")", " ", Some(")")),
            tok("second", " ", Some(&"b".repeat(85))),
            tok(".", "", Some(".")),
        ];
        let chunks = en_tokenize_stream(tokens, STREAM_MIN_PHONEMES, STREAM_MAX_PHONEMES);
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].phonemes.ends_with(".)"));
        assert!(chunks[1].phonemes.ends_with('.'));
    }

    #[test]
    fn stream_chunks_split_long_sentence_at_clause_comma() {
        let tokens = vec![
            tok("head", "", Some(&"a".repeat(100))),
            tok(",", " ", Some(",")),
            tok("tail", "", Some(&"b".repeat(80))),
            tok(".", "", Some(".")),
        ];
        let chunks = en_tokenize_stream(tokens, STREAM_MIN_PHONEMES, STREAM_MAX_PHONEMES);
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].phonemes.ends_with(','));
        assert!(
            (STREAM_MIN_PHONEMES..=STREAM_MAX_PHONEMES)
                .contains(&chunks[0].phonemes.chars().count())
        );
        assert!(
            (STREAM_MIN_PHONEMES..=STREAM_MAX_PHONEMES)
                .contains(&chunks[1].phonemes.chars().count())
        );
    }

    #[test]
    fn stream_chunks_fall_back_on_unpunctuated_over_budget_run() {
        let tokens = vec![
            tok("w1", " ", Some(&"x".repeat(90))),
            tok("w2", " ", Some(&"y".repeat(90))),
            tok("w3", "", Some(&"z".repeat(40))),
        ];
        let chunks = en_tokenize_stream(tokens, STREAM_MIN_PHONEMES, STREAM_MAX_PHONEMES);
        assert!(chunks.len() >= 2);
        let non_empty: Vec<&TextChunk> = chunks.iter().filter(|c| !c.phonemes.is_empty()).collect();
        let joined: String = non_empty.iter().map(|c| c.phonemes.as_str()).collect();
        assert_eq!(joined.chars().filter(|&c| c == 'x').count(), 90);
        assert_eq!(joined.chars().filter(|&c| c == 'y').count(), 90);
        assert_eq!(joined.chars().filter(|&c| c == 'z').count(), 40);
    }

    #[test]
    fn batch_en_tokenize_keeps_300_phonemes_in_one_chunk() {
        let tokens = vec![
            tok("a", "", Some(&"x".repeat(300))),
            tok(".", "", Some(".")),
        ];
        let chunks = en_tokenize(tokens);
        assert_eq!(chunks.len(), 1);
    }
}
