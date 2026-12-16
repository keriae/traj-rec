package sqlite

import (
	"sort"
	"strings"
	"unicode"
)

// Tokenize converts multilingual text (English, Portuguese, code identifiers, and CJK)
// into whitespace-separated tokens suitable for SQLite FTS5 BM25 indexing and querying:
//   - ASCII/Latin alphanumeric runs are lowercased; snake_case / kebab-case identifiers emit
//     both the full token and split sub-tokens so code symbols match partial and exact queries.
//   - CJK character runs (Chinese/Japanese/Korean) are split into overlapping bigrams
//     (matching recall-eval's FTS5 tokenizer) so unsegmented Chinese text achieves high recall.
func Tokenize(text string) []string {
	lower := strings.ToLower(text)
	runes := []rune(lower)
	var out []string
	n := len(runes)
	i := 0
	for i < n {
		r := runes[i]
		if isCJK(r) {
			j := i
			for j < n && isCJK(runes[j]) {
				j++
			}
			run := runes[i:j]
			if len(run) == 1 {
				out = append(out, string(run))
			} else {
				for k := 0; k < len(run)-1; k++ {
					out = append(out, string(run[k:k+2]))
				}
			}
			i = j
			continue
		}
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' {
			j := i
			for j < n && (unicode.IsLetter(runes[j]) || unicode.IsDigit(runes[j]) || runes[j] == '_') && !isCJK(runes[j]) {
				j++
			}
			tok := strings.Trim(string(runes[i:j]), "_")
			if tok != "" {
				out = append(out, tok)
				if strings.Contains(tok, "_") {
					for _, sub := range strings.Split(tok, "_") {
						if len(sub) >= 2 {
							out = append(out, sub)
						}
					}
				}
			}
			i = j
			continue
		}
		i++
	}
	return out
}

// TokenizeForIndex returns the space-joined token string stored in chunks_fts.
func TokenizeForIndex(text string) string {
	return strings.Join(Tokenize(text), " ")
}

// highDFStopwords are ultra-frequent function words (EN / PT / ZH) stripped ONLY at query time
// to avoid scanning tens of thousands of posting-list entries in FTS5 OR queries.
var highDFStopwords = map[string]struct{}{
	// English function words
	"a": {}, "an": {}, "the": {}, "and": {}, "or": {}, "of": {}, "in": {}, "on": {}, "at": {},
	"to": {}, "for": {}, "with": {}, "by": {}, "from": {}, "as": {}, "is": {}, "are": {},
	"was": {}, "were": {}, "be": {}, "been": {}, "being": {}, "it": {}, "its": {}, "this": {},
	"that": {}, "these": {}, "those": {}, "what": {}, "which": {}, "who": {}, "whom": {},
	"how": {}, "when": {}, "where": {}, "why": {}, "did": {}, "do": {}, "does": {}, "done": {},
	"have": {}, "has": {}, "had": {}, "will": {}, "would": {}, "should": {}, "could": {},
	"can": {}, "may": {}, "might": {}, "about": {}, "into": {}, "over": {}, "after": {},
	"before": {}, "between": {}, "there": {}, "their": {}, "they": {}, "them": {}, "we": {},
	"our": {}, "you": {}, "your": {}, "i": {}, "my": {}, "me": {}, "he": {}, "she": {}, "his": {}, "her": {},
	// Portuguese function words (disjoint from English list above)
	"o": {}, "os": {}, "e": {}, "de": {}, "da": {}, "dos": {}, "das": {}, "em": {},
	"no": {}, "na": {}, "nos": {}, "nas": {}, "um": {}, "uma": {}, "que": {}, "para": {},
	"com": {}, "por": {}, "se": {}, "foi": {}, "como": {}, "qual": {}, "quais": {}, "ao": {}, "aos": {},
	// High-DF Chinese bigrams
	"什么": {}, "怎么": {}, "如何": {}, "为什么": {}, "可以": {}, "是否": {}, "一个": {}, "这个": {}, "那个": {},
}

// BuildFTSQuery constructs a fast, informative FTS5 OR query from deduplicated query tokens:
//   - strips ultra-high-DF function words (falling back to all tokens if everything was filtered)
//   - prioritizes informative longer tokens / code identifiers instead of alphabetical truncation
//     so late-alphabet terms and CJK bigrams are never silently discarded.
func BuildFTSQuery(query string) string {
	toks := Tokenize(query)
	if len(toks) == 0 {
		return ""
	}
	seen := make(map[string]struct{}, len(toks))
	filtered := make([]string, 0, len(toks))
	allUniq := make([]string, 0, len(toks))
	for _, t := range toks {
		if _, ok := seen[t]; ok {
			continue
		}
		seen[t] = struct{}{}
		allUniq = append(allUniq, t)
		if _, stop := highDFStopwords[t]; !stop && len([]rune(t)) >= 2 {
			filtered = append(filtered, t)
		}
	}
	uniq := filtered
	if len(uniq) == 0 {
		uniq = allUniq
	}
	// Prioritize informative longer tokens (identifiers, numbers, domain terms) while keeping
	// deterministic tie-breaking by original query order (stable sort).
	if len(uniq) > 28 {
		sort.SliceStable(uniq, func(i, j int) bool {
			li, lj := len([]rune(uniq[i])), len([]rune(uniq[j]))
			if li != lj {
				return li > lj
			}
			return false
		})
		uniq = uniq[:28]
	}
	parts := make([]string, len(uniq))
	for i, t := range uniq {
		escaped := strings.ReplaceAll(t, `"`, `""`)
		parts[i] = `"` + escaped + `"`
	}
	return strings.Join(parts, " OR ")
}

// BuildFTSQueryRaw constructs an FTS5 OR query without stopword or single-rune filtering
// (matching the pre-stopword-filter baseline for latency-vs-accuracy ablations).
func BuildFTSQueryRaw(query string) string {
	toks := Tokenize(query)
	if len(toks) == 0 {
		return ""
	}
	seen := make(map[string]struct{}, len(toks))
	uniq := make([]string, 0, len(toks))
	for _, t := range toks {
		if _, ok := seen[t]; ok {
			continue
		}
		seen[t] = struct{}{}
		uniq = append(uniq, t)
		if len(uniq) >= 28 {
			break
		}
	}
	parts := make([]string, len(uniq))
	for i, t := range uniq {
		escaped := strings.ReplaceAll(t, `"`, `""`)
		parts[i] = `"` + escaped + `"`
	}
	return strings.Join(parts, " OR ")
}

func isCJK(r rune) bool {
	return (r >= 0x3040 && r <= 0x30FF) || // Hiragana & Katakana
		(r >= 0x3400 && r <= 0x4DBF) || // CJK Unified Ideographs Extension A
		(r >= 0x4E00 && r <= 0x9FFF) || // CJK Unified Ideographs
		(r >= 0xF900 && r <= 0xFAFF) // CJK Compatibility Ideographs
}
