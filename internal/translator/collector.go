package translator

import (
	"encoding/json"
	"strings"
	"sync"
	"unicode/utf8"
)

// maxSentenceRunes flushes a translated sentence that never ends in
// punctuation, so a long monologue still produces transcript events.
const maxSentenceRunes = 300

// Collector consumes the non-audio events of one translation session and
// reports, through its callbacks:
//
//   - OnTranscript: a completed translated sentence and the source words it
//     came from;
//   - OnLanguage: the input language, once, when detection is on and the
//     evidence is sufficient;
//   - OnError: an `error` event from the provider.
//
// Feed is safe for concurrent use; callbacks run on the caller's goroutine.
type Collector struct {
	OnTranscript func(source, translated string)
	OnLanguage   func(language string, confidence float64)
	OnError      func(code, message string)

	Detector      Detector // nil disables detection
	MinWords      int
	MinConfidence float64

	mu       sync.Mutex
	source   strings.Builder // source words since the last flushed sentence
	said     strings.Builder // translated words of the current sentence
	heard    strings.Builder // all source words, for detection
	detected bool
}

type serverEvent struct {
	Type  string `json:"type"`
	Delta string `json:"delta"`
	Error *struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

// Feed handles one raw server event.
func (c *Collector) Feed(raw []byte) {
	var ev serverEvent
	if json.Unmarshal(raw, &ev) != nil {
		return
	}
	switch ev.Type {
	case "session.input_transcript.delta":
		c.onSource(ev.Delta)
	case "session.output_transcript.delta":
		c.onTranslated(ev.Delta)
	case "error":
		if ev.Error != nil && c.OnError != nil {
			c.OnError(ev.Error.Code, ev.Error.Message)
		}
	case "session.closed":
		c.Flush()
	}
}

func (c *Collector) onSource(delta string) {
	var lang string
	var conf float64
	c.mu.Lock()
	c.source.WriteString(delta)
	if c.Detector != nil && !c.detected {
		c.heard.WriteString(delta)
		text := c.heard.String()
		if evidence(text) >= c.MinWords {
			if l, cf := c.Detector.Detect(text); l != "" && cf >= c.MinConfidence {
				c.detected, lang, conf = true, l, cf
			}
		}
	}
	c.mu.Unlock()
	if lang != "" && c.OnLanguage != nil {
		c.OnLanguage(lang, conf)
	}
}

func (c *Collector) onTranslated(delta string) {
	c.mu.Lock()
	c.said.WriteString(delta)
	s := strings.TrimSpace(c.said.String())
	done := endsSentence(s) || utf8.RuneCountInString(s) >= maxSentenceRunes
	c.mu.Unlock()
	if done {
		c.Flush()
	}
}

// Flush reports any pending translated sentence. Called at sentence ends,
// when the session closes, and by the leg on teardown.
func (c *Collector) Flush() {
	c.mu.Lock()
	src := strings.TrimSpace(c.source.String())
	dst := strings.TrimSpace(c.said.String())
	if dst == "" {
		c.mu.Unlock()
		return
	}
	c.source.Reset()
	c.said.Reset()
	c.mu.Unlock()
	if c.OnTranscript != nil {
		c.OnTranscript(src, dst)
	}
}

func endsSentence(s string) bool {
	for _, end := range []string{".", "?", "!", "。", "？", "！", "…"} {
		if strings.HasSuffix(s, end) {
			return true
		}
	}
	return false
}

// evidence approximates a word count. Text without spaces (Chinese,
// Japanese) counts two characters as a word.
func evidence(text string) int {
	words := len(strings.Fields(text))
	if cjk := utf8.RuneCountInString(strings.Join(strings.Fields(text), "")) / 2; words <= 1 && cjk > words {
		return cjk
	}
	return words
}
