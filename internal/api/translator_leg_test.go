package api

import (
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/VoiceBlender/voiceblender/internal/events"
	"github.com/gobwas/ws"
	"github.com/gobwas/ws/wsutil"
)

// fakeOpenAITranslate accepts one translation session, records the client's
// frames and sends scripted server events.
type fakeOpenAITranslate struct {
	mu     sync.Mutex
	query  string
	auth   string
	frames []string
	conn   chan struct{}
	send   chan []byte
}

func startFakeOpenAITranslate(t *testing.T) (*fakeOpenAITranslate, string) {
	t.Helper()
	f := &fakeOpenAITranslate{conn: make(chan struct{}), send: make(chan []byte, 8)}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		f.query, f.auth = r.URL.RawQuery, r.Header.Get("Authorization")
		f.mu.Unlock()
		c, _, _, err := ws.UpgradeHTTP(r, w)
		if err != nil {
			return
		}
		defer c.Close()
		close(f.conn)
		go func() {
			for b := range f.send {
				_ = wsutil.WriteServerText(c, b)
			}
		}()
		for {
			data, op, err := wsutil.ReadClientData(c)
			if err != nil {
				return
			}
			if op == ws.OpText {
				f.mu.Lock()
				f.frames = append(f.frames, string(data))
				f.mu.Unlock()
			}
		}
	}))
	t.Cleanup(srv.Close)
	return f, "ws" + strings.TrimPrefix(srv.URL, "http") + "/v1/realtime/translations"
}

func (f *fakeOpenAITranslate) textFrames() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.frames...)
}

func collectEvents(s *Server) (func(events.EventType) []events.Event, func()) {
	var mu sync.Mutex
	var got []events.Event
	unsub := s.Bus.Subscribe(func(e events.Event) {
		mu.Lock()
		got = append(got, e)
		mu.Unlock()
	})
	return func(t events.EventType) []events.Event {
		mu.Lock()
		defer mu.Unlock()
		var out []events.Event
		for _, e := range got {
			if e.Type == t {
				out = append(out, e)
			}
		}
		return out
	}, unsub
}

func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func TestTranslatorLeg_Validation(t *testing.T) {
	s := newTestServer(t)
	s.Config.OpenAIAPIKey = "sk-test"
	for body, code := range map[string]int{
		`{"type":"translator"}`:                                                        http.StatusBadRequest,
		`{"type":"translator","translator":{}}`:                                        http.StatusBadRequest,
		`{"type":"translator","translator":{"target_language":"pl"}}`:                  http.StatusBadRequest,
		`{"type":"translator","translator":{"target_language":"en","provider":"x"}}`:   http.StatusBadRequest,
		`{"type":"translator","translator":{"target_language":"en"},"room_id":"nope"}`: http.StatusNotFound,
	} {
		if w := doRequest(s, http.MethodPost, "/v1/legs", body); w.Code != code {
			t.Errorf("%s: got %d %s, want %d", body, w.Code, w.Body.String(), code)
		}
	}
	s.Config.OpenAIAPIKey = ""
	if w := doRequest(s, http.MethodPost, "/v1/legs", `{"type":"translator","translator":{"target_language":"en"}}`); w.Code != http.StatusServiceUnavailable {
		t.Errorf("no key: got %d, want 503", w.Code)
	}
}

func TestTranslatorLeg_SessionLifecycle(t *testing.T) {
	fake, url := startFakeOpenAITranslate(t)
	s := newTestServer(t)
	s.Config.OpenAIAPIKey = "sk-test"
	s.Config.OpenAITranslateURL = url
	s.Config.OpenAITranslateModel = "gpt-realtime-translate"
	s.Config.TranslatorDetectMinWords = 5
	s.Config.TranslatorDetectMinConfidence = 0.5
	byType, unsub := collectEvents(s)
	defer unsub()

	w := doRequest(s, http.MethodPost, "/v1/legs",
		`{"type":"translator","app_id":"translator","translator":{"target_language":"EN","detect_language":true}}`)
	if w.Code != http.StatusCreated {
		t.Fatalf("create: %d %s", w.Code, w.Body.String())
	}
	var view LegView
	_ = json.Unmarshal(w.Body.Bytes(), &view)
	if view.Type != "translator" || view.ID == "" {
		t.Fatalf("view = %+v", view)
	}

	<-fake.conn
	eventually(t, "leg.connected", func() bool { return len(byType(events.LegConnected)) == 1 })
	if fake.query != "model=gpt-realtime-translate" || fake.auth != "Bearer sk-test" {
		t.Errorf("dial query=%q auth=%q", fake.query, fake.auth)
	}
	eventually(t, "session.update", func() bool { return len(fake.textFrames()) >= 1 })
	if f := fake.textFrames()[0]; !strings.Contains(f, `"session.update"`) || !strings.Contains(f, `"language":"en"`) {
		t.Fatalf("first frame = %s", f)
	}
	for _, e := range byType(events.LegRinging) {
		if b, _ := json.Marshal(e.Data); strings.Contains(string(b), "sk-test") {
			t.Fatal("API key leaked into leg.ringing")
		}
	}

	// Translated audio, transcripts, a detection-worthy source sentence, an error.
	fake.send <- []byte(`{"type":"session.output_audio.delta","delta":"` + base64.StdEncoding.EncodeToString(make([]byte, 960)) + `"}`)
	fake.send <- []byte(`{"type":"session.input_transcript.delta","delta":"Bonjour, je vous appelle pour le rendez-vous de demain matin."}`)
	fake.send <- []byte(`{"type":"session.output_transcript.delta","delta":"Hello, I am calling about tomorrow morning's appointment."}`)
	fake.send <- []byte(`{"type":"error","error":{"code":"rate_limit","message":"slow down"}}`)

	eventually(t, "translator.transcript", func() bool { return len(byType(events.TranslatorTranscript)) == 1 })
	tr := byType(events.TranslatorTranscript)[0].Data.(*events.TranslatorTranscriptData)
	if !strings.HasPrefix(tr.SourceText, "Bonjour") || !strings.HasPrefix(tr.TranslatedText, "Hello") || tr.LegID != view.ID {
		t.Errorf("transcript = %+v", tr)
	}
	eventually(t, "translator.language_detected", func() bool { return len(byType(events.TranslatorLanguageDetected)) == 1 })
	if ld := byType(events.TranslatorLanguageDetected)[0].Data.(*events.TranslatorLanguageDetectedData); ld.Language != "fr" {
		t.Errorf("detected = %+v", ld)
	}
	eventually(t, "translator.error", func() bool { return len(byType(events.TranslatorError)) == 1 })

	// Hang-up ends the session with session.close.
	if w := doRequest(s, http.MethodDelete, "/v1/legs/"+view.ID, ""); w.Code != http.StatusAccepted {
		t.Fatalf("delete: %d %s", w.Code, w.Body.String())
	}
	eventually(t, "leg.disconnected", func() bool { return len(byType(events.LegDisconnected)) == 1 })
	eventually(t, "session.close", func() bool {
		f := fake.textFrames()
		return len(f) > 0 && f[len(f)-1] == `{"type":"session.close"}`
	})
	close(fake.send)
}
