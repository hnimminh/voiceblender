package translator

import "github.com/abadojack/whatlanggo"

// Detector identifies the language of a transcript. Detect returns an
// output-language code ("es") and a confidence in [0,1], or "" when it
// cannot decide.
//
// The default implementation is whatlanggo: offline, dependency-free and
// small. It is weak on very short Latin-script phrases, but its wrong
// answers come with low confidence, so the Collector's thresholds (enough
// words, enough confidence) make it wait rather than guess. A heavier,
// more accurate library (lingua-go embeds ~120 MB of models) can be dropped
// in behind this interface.
type Detector interface {
	Detect(text string) (language string, confidence float64)
}

// Default detection thresholds, tuned for whatlanggo on phone speech.
const (
	DefaultMinWords      = 5
	DefaultMinConfidence = 0.5
)

type whatlangDetector struct {
	opts whatlanggo.Options
}

// NewDetector returns the default detector, restricted to OutputLanguages:
// fewer candidates, fewer mistakes, and the result is always a language a
// translator leg can speak.
func NewDetector() Detector {
	wl := map[whatlanggo.Lang]bool{}
	for _, l := range []whatlanggo.Lang{
		whatlanggo.Eng, whatlanggo.Fra, whatlanggo.Spa, whatlanggo.Por, whatlanggo.Deu,
		whatlanggo.Ita, whatlanggo.Jpn, whatlanggo.Kor, whatlanggo.Cmn, whatlanggo.Rus,
		whatlanggo.Hin, whatlanggo.Ind, whatlanggo.Vie,
	} {
		wl[l] = true
	}
	return whatlangDetector{opts: whatlanggo.Options{Whitelist: wl}}
}

func (d whatlangDetector) Detect(text string) (string, float64) {
	info := whatlanggo.DetectWithOptions(text, d.opts)
	code := info.Lang.Iso6391()
	if !Supported(code) {
		return "", 0
	}
	return code, info.Confidence
}
