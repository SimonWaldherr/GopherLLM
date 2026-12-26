package hestia

import (
	"context"
	"io"
	"os"
	"strings"
	"testing"
	"time"
)

// Opt-in real-model checks. Run independently on constrained hosts. No model
// or recording is fetched, and only the simulator is available to the tests.
func TestLocalVoxtralTurn(t *testing.T) {
	model, sample, expected := os.Getenv("HESTIA_TEST_VOXTRAL"), os.Getenv("HESTIA_TEST_PCM16"), os.Getenv("HESTIA_TEST_PHRASE")
	if model == "" || sample == "" || expected == "" {
		t.Skip("set HESTIA_TEST_VOXTRAL, HESTIA_TEST_PCM16 and HESTIA_TEST_PHRASE")
	}
	file, err := os.Open(sample)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	pcm, err := io.ReadAll(io.LimitReader(file, MaxVoicePCMBytes+1))
	if err != nil || len(pcm) == 0 || checkVoicePCM(len(pcm), 0) != nil {
		t.Fatal("expected up to 30 s of 16 kHz mono PCM16LE")
	}
	cfg := DefaultConfig()
	cfg.Speech = SpeechConfig{Backend: SpeechVoxtral, ModelPath: model}
	app := testLocalModel(t, cfg)
	ctx := t.Context()
	turn, err := app.StartVoiceTurn(ctx, "offline-test")
	if err != nil {
		t.Fatal(err)
	}
	for len(pcm) > 0 {
		n := min(len(pcm), 16000)
		if _, err = app.PushVoiceAudio(ctx, turn.ID, pcm[:n]); err != nil {
			t.Fatal(err)
		}
		pcm = pcm[n:]
	}
	start := time.Now()
	result, err := app.FinishVoiceTurn(ctx, turn.ID)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("final recognition and planning %s, %d characters, status %s", time.Since(start), len([]rune(result.InputText)), result.Status)
	if result.Status != TurnCompleted || !strings.Contains(strings.ToLower(result.InputText), strings.ToLower(expected)) {
		t.Error("expected phrase missing or voice turn failed")
	}
}

func TestLocalMinistralTurn(t *testing.T) {
	path := os.Getenv("HESTIA_TEST_MINISTRAL")
	if path == "" {
		t.Skip("set HESTIA_TEST_MINISTRAL")
	}
	cfg := DefaultConfig()
	cfg.ChatModelPath = path
	cfg.LowMemory = true
	app := testLocalModel(t, cfg)
	start := time.Now()
	result, err := app.ProcessText(t.Context(), "offline-test", "Was ist die Hauptstadt von Frankreich?")
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("chat %s, answer %q", time.Since(start), result.Result)
	if result.Status != TurnCompleted || !strings.Contains(strings.ToLower(result.Result), "paris") {
		t.Error("unexpected answer")
	}
	ctx := context.WithValue(t.Context(), sessionKey{}, session{Room: "Küche", Control: true})
	app.modelPlanner = true
	result, err = app.ProcessText(ctx, "offline-test", "Bitte aktiviere die Lampe in der Küche und deaktiviere das Flurlicht im Flur.")
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("compound plan: %s, %d candidates, %d ms", result.Status, len(result.Candidates), result.Timing["plan_ms"])
	if result.Status != TurnClarifying || len(result.Candidates) != 2 || len(result.Proposal.Steps) != 2 || result.Proposal.Steps[0].Action != "on" || result.Proposal.Steps[1].Action != "off" {
		t.Error("no validated two-step proposal")
	}
	state, err := app.Adapter.State(ctx, "sim:light_kitchen")
	if err != nil || state["power"] != false {
		t.Error("device changed before confirmation")
	}
}
func testLocalModel(t *testing.T, cfg Config) *App {
	t.Helper()
	cfg.LocalOnly = true
	cfg.DataDir = t.TempDir()
	start := time.Now()
	runtime, err := OpenRuntime(t.Context(), cfg, "", io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := runtime.Close(); err != nil {
			t.Error(err)
		}
	})
	t.Logf("load %s", time.Since(start))
	return runtime.App
}
