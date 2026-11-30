package engine

import "fmt"

// renderCodestralFIM uses the Mistral V2/V3 tokenizer format
// <s>[SUFFIX]{suffix}[PREFIX]{prefix}. The suffix is encoded without the
// implicit SentencePiece prefix space, which would change the code.
func (r *Runner) renderCodestralFIM(prefix, suffix string) ([]uint32, error) {
	prefixID, havePrefix := r.tok.SpecialID("[PREFIX]")
	suffixID, haveSuffix := r.tok.SpecialID("[SUFFIX]")
	if !havePrefix || !haveSuffix {
		return nil, fmt.Errorf("Codestral fill-in-the-middle completion requires [PREFIX] and [SUFFIX] tokens in the GGUF vocabulary")
	}
	tokens := make([]uint32, 0, 3+len(prefix)/3+len(suffix)/3)
	tokens = append(tokens, r.tok.BOSID, suffixID)
	tokens = append(tokens, r.tok.EncodeContinuation(suffix)...)
	tokens = append(tokens, prefixID)
	return append(tokens, r.tok.EncodeWithoutBOS(prefix)...), nil
}
