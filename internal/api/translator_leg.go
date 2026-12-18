package api

import (
	"encoding/json"
	"errors"
	"net/http"

	"github.com/VoiceBlender/voiceblender/internal/events"
	"github.com/VoiceBlender/voiceblender/internal/leg"
	"github.com/VoiceBlender/voiceblender/internal/translator"
	"github.com/VoiceBlender/voiceblender/internal/wsmedia"
)

// translatorIngressBufferMs holds translated audio that arrives faster than
// real time. The translation model sends speech in bursts; the default 1 s
// WebSocket ingress buffer would drop the tail of a long sentence.
const translatorIngressBufferMs = 20000

// translatorDetector is shared by every translator leg: the detector is
// stateless and its language tables are built once.
var translatorDetector = translator.NewDetector()

// createTranslatorLeg handles POST /v1/legs with type=translator.
func (s *Server) createTranslatorLeg(w http.ResponseWriter, r *http.Request, req CreateLegRequest) {
	view, err := s.doCreateTranslatorLeg(req)
	if err != nil {
		handleAPIError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, view)
}

// doCreateTranslatorLeg creates a translator leg: an outbound WebSocket leg
// dialled to the translation provider with the openai_translate wire
// format. The leg is a normal leg from then on: it joins rooms with a role,
// follows the routing matrix, emits leg.* events and ends with a hang-up.
// Shared by the REST handler and VSI create_leg.
func (s *Server) doCreateTranslatorLeg(req CreateLegRequest) (LegView, error) {
	params, err := s.translatorParams(req)
	if err != nil {
		return LegView{}, err
	}
	if req.RoomID != "" {
		if _, ok := s.RoomMgr.Get(req.RoomID); !ok {
			return LegView{}, newAPIError(http.StatusNotFound, "room %s not found", req.RoomID)
		}
	}

	textOff := false
	cfg := wsmedia.Config{
		SampleRate:      translator.SampleRate,
		WireFormat:      wsmedia.WireOpenAITranslate,
		PingInterval:    -1, // the provider does not answer VoiceBlender's JSON ping
		ReadTimeout:     -1, // and may stay silent while nobody speaks
		IngressBufferMs: translatorIngressBufferMs,
		TextEnabled:     &textOff,
		Headers:         http.Header{"Authorization": []string{"Bearer " + params.APIKey}},
		Prelude:         [][]byte{params.SessionUpdate()},
		CloseFrame:      translator.CloseFrame,
		Log:             s.Log,
	}
	if err := cfg.Validate(); err != nil {
		return LegView{}, newAPIError(http.StatusInternalServerError, "translator config: %v", err)
	}

	l := leg.NewTranslatorPendingLeg(cfg.SampleRate, s.Log)
	if req.AppID != "" {
		l.SetAppID(req.AppID)
	}
	s.LegMgr.Add(l)
	if req.WebhookURL != "" {
		s.Webhooks.SetLegWebhook(l.ID(), req.WebhookURL, req.WebhookSecret)
	}
	s.applyCustomData(l.ID(), req.CustomData)

	s.Bus.Publish(events.LegRinging, &events.LegRingingData{
		LegScope: events.LegScope{LegID: l.ID(), AppID: l.AppID()},
		LegType:  string(l.Type()),
		URI:      params.URL,
	})

	// The key travels only in the dial headers, never in events or logs.
	dialReq := req
	dialReq.Headers = nil
	go s.runWSOutboundDial(l, dialReq, params.DialURL(), cfg, func(tr *wsmedia.Transport) {
		col := s.translatorCollector(l, params)
		tr.SetOnControl(func(raw json.RawMessage) { col.Feed(raw) })
		go func() {
			<-tr.Done()
			col.Flush()
		}()
	})

	s.Log.Info("translator leg created", "leg_id", l.ID(), "target_language", params.TargetLanguage,
		"model", params.Model, "detect_language", params.DetectLanguage)
	return s.toLegView(l), nil
}

// translatorParams resolves request fields against server configuration.
func (s *Server) translatorParams(req CreateLegRequest) (translator.Params, error) {
	if req.Translator == nil {
		return translator.Params{}, newAPIError(http.StatusBadRequest, "translator is required for type=translator")
	}
	t := req.Translator
	p := translator.Params{
		Provider:       t.Provider,
		TargetLanguage: t.TargetLanguage,
		Model:          firstNonEmptyString(t.Model, s.Config.OpenAITranslateModel),
		APIKey:         firstNonEmptyString(t.APIKey, s.Config.OpenAIAPIKey),
		URL:            s.Config.OpenAITranslateURL,
		NoiseReduction: t.NoiseReduction,
		DetectLanguage: t.DetectLanguage,
	}
	if err := p.Validate(); err != nil {
		if errors.Is(err, translator.ErrNoAPIKey) {
			return p, newAPIError(http.StatusServiceUnavailable, "%s", err.Error())
		}
		return p, newAPIError(http.StatusBadRequest, "%s", err.Error())
	}
	return p, nil
}

// translatorCollector turns the session's transcript and error events into
// translator.* events for this leg.
func (s *Server) translatorCollector(l *leg.WebSocketLeg, p translator.Params) *translator.Collector {
	scope := func() events.LegRoomScope {
		return events.LegRoomScope{LegID: l.ID(), RoomID: l.RoomID(), AppID: l.AppID()}
	}
	col := &translator.Collector{
		OnTranscript: func(source, translated string) {
			s.Bus.Publish(events.TranslatorTranscript, &events.TranslatorTranscriptData{
				LegRoomScope: scope(), SourceText: source, TranslatedText: translated,
			})
		},
		OnError: func(code, message string) {
			s.Log.Warn("translator provider error", "leg_id", l.ID(), "code", code, "message", message)
			s.Bus.Publish(events.TranslatorError, &events.TranslatorErrorData{
				LegRoomScope: scope(), Code: code, Message: message,
			})
		},
	}
	if p.DetectLanguage {
		col.Detector = translatorDetector
		col.MinWords = s.Config.TranslatorDetectMinWords
		col.MinConfidence = s.Config.TranslatorDetectMinConfidence
		col.OnLanguage = func(language string, confidence float64) {
			s.Log.Info("translator detected language", "leg_id", l.ID(), "language", language, "confidence", confidence)
			s.Bus.Publish(events.TranslatorLanguageDetected, &events.TranslatorLanguageDetectedData{
				LegRoomScope: scope(), Language: language, Confidence: confidence,
			})
		}
	}
	return col
}

func firstNonEmptyString(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}
