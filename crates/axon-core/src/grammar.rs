//! LV-1: the GBNF grammar (xgrammar dialect) of the card-taught Axon subset.

/// The served grammar text (`axon grammar` prints it verbatim).
pub const GRAMMAR: &str = include_str!("../grammar/axon.gbnf");

/// Hard cap on the served grammar size, in bytes.
pub const MAX_GRAMMAR_BYTES: usize = 16_384;

/// `Err` with the measured size when `g` exceeds [`MAX_GRAMMAR_BYTES`].
pub fn check_grammar_size(g: &str) -> Result<(), String> {
    if g.len() > MAX_GRAMMAR_BYTES {
        return Err(format!(
            "grammar is {} bytes, over the {} byte cap",
            g.len(),
            MAX_GRAMMAR_BYTES
        ));
    }
    Ok(())
}
