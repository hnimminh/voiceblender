package wsmedia

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gobwas/ws"
	"github.com/gobwas/ws/wsutil"
)

// fakeTranslateServer is a minimal OpenAI realtime-translation peer: it
// records every text frame the client sends and lets the test push server
// events back.
type fakeTranslateServer struct {
	mu     sync.Mutex
	frames []string
	auth   string
	conn   net.Conn
	ready  chan struct{}
	closed chan struct{}
}

func startFakeTranslateServer(t *testing.T) (*fakeTranslateServer, string) {
	t.Helper()
	f := &fakeTranslateServer{ready: make(chan struct{}), closed: make(chan struct{})}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.auth = r.Header.Get("Authorization")
		conn, _, _, err := ws.UpgradeHTTP(r, w)
		if err != nil {
			return
		}
		f.mu.Lock()
		f.conn = conn
		f.mu.Unlock()
		close(f.ready)
		defer close(f.closed)
		for {
			data, op, err := wsutil.ReadClientData(conn)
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
	return f, "ws" + strings.TrimPrefix(srv.URL, "http")
}

func (f *fakeTranslateServer) send(t *testing.T, v any) {
	t.Helper()
	b, _ := json.Marshal(v)
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := wsutil.WriteServerText(f.conn, b); err != nil {
		t.Fatalf("server write: %v", err)
	}
}

func (f *fakeTranslateServer) textFrames() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.frames...)
}

func waitUntil(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func translateConfig() Config {
	return Config{
		SampleRate:      24000,
		WireFormat:      WireOpenAITranslate,
		PingInterval:    -1,
		ReadTimeout:     -1,
		IngressBufferMs: 20000,
		Headers:         http.Header{"Authorization": []string{"Bearer sk-test"}},
		Prelude:         [][]byte{[]byte(`{"type":"session.update","session":{"audio":{"output":{"language":"en"}}}}`)},
		CloseFrame:      []byte(`{"type":"session.close"}`),
		Log:             testLogger(),
	}
}

func tonePCM(samples int) []byte {
	b := make([]byte, samples*2)
	for i := 0; i < samples; i++ {
		binary.LittleEndian.PutUint16(b[i*2:], uint16(1000+i))
	}
	return b
}

func TestOpenAITranslateConfigValid(t *testing.T) {
	cfg := translateConfig()
	if err := cfg.Validate(); err != nil {
		t.Fatalf("validate: %v", err)
	}
	if cfg.PingInterval >= 0 || cfg.ReadTimeout >= 0 {
		t.Fatalf("negative ping/read timeout must stay disabled, got %v / %v", cfg.PingInterval, cfg.ReadTimeout)
	}
	codec, err := CodecFromConfig(cfg)
	if err != nil {
		t.Fatalf("codec: %v", err)
	}
	if _, ok := codec.(TextAudioDecoder); !ok {
		t.Fatal("openai_translate codec must decode audio from text frames")
	}
}

func TestOpenAITranslateCodec(t *testing.T) {
	c := openAITranslateS16LE{}
	pcm := []int16{1, -2, 300, -32768}
	payload, op, err := c.Encode(pcm)
	if err != nil || op != ws.OpText {
		t.Fatalf("encode: op=%v err=%v", op, err)
	}
	var ev openAIAppend
	if err := json.Unmarshal(payload, &ev); err != nil {
		t.Fatal(err)
	}
	if ev.Type != "session.input_audio_buffer.append" {
		t.Errorf("type = %q", ev.Type)
	}
	raw, _ := base64.StdEncoding.DecodeString(ev.Audio)
	if !bytes.Equal(raw, pcmToBytes(pcm)) {
		t.Error("audio payload corrupted")
	}

	delta, _ := json.Marshal(openAIDelta{Type: OpenAIOutputAudioDelta, Delta: ev.Audio})
	got, handled, err := c.DecodeText(delta)
	if !handled || err != nil || len(got) != len(pcm) || got[2] != 300 {
		t.Fatalf("decode delta: handled=%v err=%v pcm=%v", handled, err, got)
	}
	for _, other := range []string{
		`{"type":"session.output_transcript.delta","delta":"Hello"}`,
		`{"type":"session.input_transcript.delta","delta":"session.output_audio.delta"}`,
		`{"type":"error","error":{"code":"x","message":"y"}}`,
		`not json`,
	} {
		if _, handled, _ := c.DecodeText([]byte(other)); handled {
			t.Errorf("non-audio frame treated as audio: %s", other)
		}
	}
}

// End to end over a real WebSocket: prelude first, audio out as append
// events, translated audio in, other events to OnControl, close frame last.
func TestOpenAITranslateTransport(t *testing.T) {
	srv, url := startFakeTranslateServer(t)
	cfg := translateConfig()
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	tr, _, err := DialClient(context.Background(), url, cfg)
	if err != nil {
		t.Fatalf("dial: %v", err)
	}
	var ctlMu sync.Mutex
	var control []string
	tr.SetOnControl(func(raw json.RawMessage) {
		ctlMu.Lock()
		control = append(control, string(raw))
		ctlMu.Unlock()
	})

	out, outW := io.Pipe()
	tr.Start(out)
	<-srv.ready
	if srv.auth != "Bearer sk-test" {
		t.Errorf("Authorization = %q", srv.auth)
	}

	// Two 20 ms frames from the room mix.
	frame := tonePCM(cfg.FrameSamples())
	go func() { _, _ = outW.Write(append(append([]byte{}, frame...), frame...)) }()
	waitUntil(t, "prelude + 2 appends", func() bool { return len(srv.textFrames()) >= 3 })
	frames := srv.textFrames()
	if !strings.Contains(frames[0], `"session.update"`) {
		t.Fatalf("first frame must be the prelude, got %s", frames[0])
	}
	for _, f := range frames[1:3] {
		if !strings.Contains(f, `"session.input_audio_buffer.append"`) {
			t.Fatalf("expected an append event, got %s", f)
		}
	}

	// A burst of translated audio larger than 1 s must survive (20 s buffer).
	burst := tonePCM(24000 * 3 / 2) // 1.5 s
	srv.send(t, map[string]string{"type": OpenAIOutputAudioDelta, "delta": base64.StdEncoding.EncodeToString(burst)})
	srv.send(t, map[string]string{"type": "session.output_transcript.delta", "delta": "Hello"})

	got := make([]byte, cfg.FrameBytesPCM())
	if _, err := io.ReadFull(tr.AudioReader(), got); err != nil {
		t.Fatalf("read translated audio: %v", err)
	}
	if !bytes.Equal(got, burst[:len(got)]) {
		t.Error("translated audio corrupted")
	}
	waitUntil(t, "transcript on OnControl", func() bool {
		ctlMu.Lock()
		defer ctlMu.Unlock()
		return len(control) == 1 && strings.Contains(control[0], "output_transcript")
	})
	if drops := tr.AudioDropsBytes(); drops != 0 {
		t.Errorf("dropped %d bytes of a 1.5 s burst", drops)
	}

	_ = tr.Close()
	<-srv.closed
	frames = srv.textFrames()
	if last := frames[len(frames)-1]; last != `{"type":"session.close"}` {
		t.Errorf("last frame = %s, want session.close", last)
	}
}
