// Package translator holds the provider-specific parts of a translator leg:
// the OpenAI realtime-translation session settings, the collector that turns
// the session's transcript events into VoiceBlender events, and the
// input-language detector.
//
// The audio path itself (24 kHz PCM16 in `session.input_audio_buffer.append`
// events out, `session.output_audio.delta` events in) is the wsmedia
// `openai_translate` wire format; this package never touches audio.
package translator

import (
	"encoding/json"
	"fmt"
	"net/url"
	"strings"
)

// SampleRate is the audio rate of OpenAI's translation model, in and out.
const SampleRate = 24000

// Defaults for a translator leg. Each can be overridden by configuration
// (OPENAI_TRANSLATE_URL, OPENAI_TRANSLATE_MODEL) or per request.
const (
	DefaultURL            = "wss://api.openai.com/v1/realtime/translations"
	DefaultModel          = "gpt-realtime-translate"
	DefaultNoiseReduction = "near_field"
	TranscriptionModel    = "gpt-realtime-whisper"
	ProviderOpenAI        = "openai"
)

// OutputLanguages are the languages gpt-realtime-translate can speak. The
// input language is detected by the model (70+); a translator leg's
// target_language must be one of these.
var OutputLanguages = []string{"en", "fr", "es", "pt", "de", "it", "ja", "ko", "zh", "ru", "hi", "id", "vi"}

// NormalizeLanguage reduces a language tag to the base code this package
// works with: "EN", "en-US", "en_GB" and " fr " become "en" and "fr".
func NormalizeLanguage(tag string) string {
	tag = strings.ToLower(strings.TrimSpace(tag))
	if i := strings.IndexAny(tag, "-_"); i >= 0 {
		tag = tag[:i]
	}
	return tag
}

// Supported reports whether code (already normalised) is an output language.
func Supported(code string) bool {
	for _, l := range OutputLanguages {
		if l == code {
			return true
		}
	}
	return false
}

// Params are a translator leg's settings, as resolved from the request and
// the server configuration.
type Params struct {
	Provider       string
	TargetLanguage string
	Model          string
	APIKey         string
	URL            string // base WebSocket URL, without the model query
	NoiseReduction string // near_field, far_field or off
	DetectLanguage bool
}

// Validate normalises p in place and checks it.
func (p *Params) Validate() error {
	if p.Provider == "" {
		p.Provider = ProviderOpenAI
	}
	if p.Provider != ProviderOpenAI {
		return fmt.Errorf("unsupported translator provider %q (only %q)", p.Provider, ProviderOpenAI)
	}
	p.TargetLanguage = NormalizeLanguage(p.TargetLanguage)
	if p.TargetLanguage == "" {
		return fmt.Errorf("translator.target_language is required")
	}
	if !Supported(p.TargetLanguage) {
		return fmt.Errorf("translator.target_language %q is not supported (one of %s)",
			p.TargetLanguage, strings.Join(OutputLanguages, ", "))
	}
	if p.Model == "" {
		p.Model = DefaultModel
	}
	if p.URL == "" {
		p.URL = DefaultURL
	}
	switch p.NoiseReduction {
	case "":
		p.NoiseReduction = DefaultNoiseReduction
	case "near_field", "far_field", "off":
	default:
		return fmt.Errorf("translator.noise_reduction must be near_field, far_field or off")
	}
	if p.APIKey == "" {
		return ErrNoAPIKey
	}
	return nil
}

// ErrNoAPIKey means neither the request nor OPENAI_API_KEY provided a key.
var ErrNoAPIKey = fmt.Errorf("no OpenAI API key: set OPENAI_API_KEY or translator.api_key")

// DialURL is the WebSocket URL for the session, with the model selected.
func (p Params) DialURL() string {
	u, err := url.Parse(p.URL)
	if err != nil {
		return p.URL + "?model=" + url.QueryEscape(p.Model)
	}
	q := u.Query()
	q.Set("model", p.Model)
	u.RawQuery = q.Encode()
	return u.String()
}

// SessionUpdate is the first frame on the session: it sets the language the
// translator speaks, noise reduction, and turns on source transcription,
// which the transcript events and language detection are built from.
func (p Params) SessionUpdate() []byte {
	input := map[string]any{
		"transcription":   map[string]string{"model": TranscriptionModel},
		"noise_reduction": nil,
	}
	if p.NoiseReduction != "off" {
		input["noise_reduction"] = map[string]string{"type": p.NoiseReduction}
	}
	b, _ := json.Marshal(map[string]any{
		"type": "session.update",
		"session": map[string]any{
			"audio": map[string]any{
				"input":  input,
				"output": map[string]string{"language": p.TargetLanguage},
			},
		},
	})
	return b
}

// CloseFrame ends the session cleanly before the WebSocket closes.
var CloseFrame = []byte(`{"type":"session.close"}`)
