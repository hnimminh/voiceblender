package translator

import (
	"strings"
	"sync"
	"testing"
)

func TestNormalizeAndSupported(t *testing.T) {
	for in, want := range map[string]string{"EN": "en", "en-US": "en", "fr_FR": "fr", " zh-CN ": "zh", "": ""} {
		if got := NormalizeLanguage(in); got != want {
			t.Errorf("NormalizeLanguage(%q) = %q, want %q", in, got, want)
		}
	}
	if !Supported("vi") || Supported("pl") {
		t.Error("Supported is wrong")
	}
}

func TestParamsValidate(t *testing.T) {
	p := Params{TargetLanguage: "EN-gb", APIKey: "sk"}
	if err := p.Validate(); err != nil {
		t.Fatal(err)
	}
	if p.TargetLanguage != "en" || p.Model != DefaultModel || p.URL != DefaultURL || p.NoiseReduction != "near_field" || p.Provider != "openai" {
		t.Errorf("defaults not applied: %+v", p)
	}
	for _, bad := range []Params{
		{APIKey: "sk"},
		{TargetLanguage: "pl", APIKey: "sk"},
		{TargetLanguage: "en", APIKey: "sk", Provider: "gemini"},
		{TargetLanguage: "en", APIKey: "sk", NoiseReduction: "loud"},
	} {
		if err := bad.Validate(); err == nil {
			t.Errorf("accepted %+v", bad)
		}
	}
	if err := (&Params{TargetLanguage: "en"}).Validate(); err != ErrNoAPIKey {
		t.Errorf("missing key: %v", err)
	}
}

func TestDialURLAndSessionUpdate(t *testing.T) {
	p := Params{TargetLanguage: "es", APIKey: "sk"}
	_ = p.Validate()
	if got := p.DialURL(); got != "wss://api.openai.com/v1/realtime/translations?model=gpt-realtime-translate" {
		t.Errorf("DialURL = %s", got)
	}
	want := `{"session":{"audio":{"input":{"noise_reduction":{"type":"near_field"},"transcription":{"model":"gpt-realtime-whisper"}},"output":{"language":"es"}}},"type":"session.update"}`
	if got := string(p.SessionUpdate()); got != want {
		t.Errorf("session.update\n got  %s\n want %s", got, want)
	}
	p.NoiseReduction = "off"
	if !strings.Contains(string(p.SessionUpdate()), `"noise_reduction":null`) {
		t.Error("noise_reduction off must send null")
	}
}

func TestCollectorFlushesSentences(t *testing.T) {
	var mu sync.Mutex
	var got [][2]string
	c := &Collector{OnTranscript: func(s, d string) { mu.Lock(); got = append(got, [2]string{s, d}); mu.Unlock() }}
	for _, ev := range []string{
		`{"type":"session.input_transcript.delta","delta":"¿Diga? "}`,
		`{"type":"session.input_transcript.delta","delta":"¿Quién es?"}`,
		`{"type":"session.output_transcript.delta","delta":"Hello? "}`,
		`{"type":"session.output_transcript.delta","delta":"Who is it?"}`,
		`{"type":"session.output_transcript.delta","delta":"Wait"}`,
		`{"type":"session.closed"}`,
	} {
		c.Feed([]byte(ev))
	}
	// One event per translated sentence; the source words heard since the
	// previous event ride on the first one (pairing is approximate: the two
	// transcripts are separate streams).
	want := [][2]string{{"¿Diga? ¿Quién es?", "Hello?"}, {"", "Who is it?"}, {"", "Wait"}}
	if len(got) != len(want) {
		t.Fatalf("got %d transcripts: %v", len(got), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("transcript %d = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestCollectorErrors(t *testing.T) {
	var code, msg string
	c := &Collector{OnError: func(c, m string) { code, msg = c, m }}
	c.Feed([]byte(`{"type":"error","error":{"code":"invalid_api_key","message":"bad key"}}`))
	if code != "invalid_api_key" || msg != "bad key" {
		t.Errorf("error = %q %q", code, msg)
	}
}

type stubDetector struct {
	calls int
	lang  string
	conf  float64
}

func (s *stubDetector) Detect(string) (string, float64) { s.calls++; return s.lang, s.conf }

func TestCollectorDetectionRules(t *testing.T) {
	d := &stubDetector{lang: "es", conf: 0.9}
	var detected []string
	c := &Collector{Detector: d, MinWords: 5, MinConfidence: 0.5,
		OnLanguage: func(l string, _ float64) { detected = append(detected, l) }}
	c.Feed([]byte(`{"type":"session.input_transcript.delta","delta":"¿Diga? ¿Quién"}`))
	if d.calls != 0 || len(detected) != 0 {
		t.Fatal("decided on too few words")
	}
	c.Feed([]byte(`{"type":"session.input_transcript.delta","delta":" es? Estoy en casa."}`))
	c.Feed([]byte(`{"type":"session.input_transcript.delta","delta":" Dime."}`))
	if len(detected) != 1 || detected[0] != "es" {
		t.Fatalf("detected = %v, want exactly one es", detected)
	}

	low := &stubDetector{lang: "it", conf: 0.2}
	var none []string
	c2 := &Collector{Detector: low, MinWords: 2, MinConfidence: 0.5, OnLanguage: func(l string, _ float64) { none = append(none, l) }}
	c2.Feed([]byte(`{"type":"session.input_transcript.delta","delta":"Hello there friend"}`))
	if len(none) != 0 {
		t.Fatal("reported a low-confidence guess")
	}
}

// The real detector on phone phrases: decides on full sentences, and with
// the default thresholds never reports a wrong language for short ones.
func TestDefaultDetector(t *testing.T) {
	d := NewDetector()
	for _, tc := range []struct{ want, text string }{
		{"es", "Sí, te escucho, dime qué necesitas. Estoy en la oficina ahora mismo."},
		{"fr", "Bonjour, je vous appelle pour le rendez-vous de demain matin."},
		{"en", "Yes, I can hear you, go ahead. I am at the office right now."},
		{"de", "Hallo? Wer ist da bitte?"},
		{"ru", "Алло? Кто это?"},
		{"ja", "もしもし、どちら様ですか？"},
		{"zh", "喂？请问是哪位？"},
	} {
		if got, conf := d.Detect(tc.text); got != tc.want || conf < DefaultMinConfidence {
			t.Errorf("Detect(%q) = %s %.2f, want %s", tc.text, got, conf, tc.want)
		}
	}
	for _, short := range []string{"Hello?", "Allô ?", "Sí?", "Ja?", "Sì, la sento bene, mi dica."} {
		c := &Collector{Detector: d, MinWords: DefaultMinWords, MinConfidence: DefaultMinConfidence,
			OnLanguage: func(l string, conf float64) { t.Errorf("decided %s (%.2f) on %q", l, conf, short) }}
		c.Feed([]byte(`{"type":"session.input_transcript.delta","delta":"` + short + `"}`))
	}
}
