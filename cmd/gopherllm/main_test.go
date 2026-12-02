package main

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
	"github.com/SimonWaldherr/GopherLLM/agentos"
	"github.com/SimonWaldherr/GopherLLM/server"
)

func TestParseCLISamplerFlags(t *testing.T) {
	cfg, err := parseCLI([]string{
		"model.gguf",
		"--temp", "0.5", "--top-p", "0.85", "--top-k", "10", "--min-p", "0.1",
		"--repeat-penalty", "1.2", "--max-tokens", "64", "--mtp-draft-tokens", "3", "--seed", "42", "--prompt", "hi",
	})
	if err != nil {
		t.Fatalf("parseCLI: %v", err)
	}
	if cfg.modelSelector == nil || *cfg.modelSelector != "model.gguf" {
		t.Fatalf("modelSelector = %v", cfg.modelSelector)
	}
	s := cfg.options.Sampler
	if s.Temperature != 0.5 || s.TopP != 0.85 || s.TopK != 10 || s.MinP != 0.1 || s.RepeatPenalty != 1.2 {
		t.Fatalf("sampler = %+v", s)
	}
	if cfg.options.MaxTokens != 64 || cfg.options.MTPDraftTokens != 3 || cfg.options.Seed != 42 || cfg.prompt != "hi" {
		t.Fatalf("maxtok=%d mtp=%d seed=%d prompt=%q", cfg.options.MaxTokens, cfg.options.MTPDraftTokens, cfg.options.Seed, cfg.prompt)
	}
}

func TestParseCLIPromptLookup(t *testing.T) {
	cfg, err := parseCLI([]string{"model.gguf", "--temp", "0", "--prompt-lookup-tokens", "7", "--mtp-draft-tokens", "4"})
	if err != nil {
		t.Fatal(err)
	}
	if cfg.options.PromptLookupTokens != 7 || cfg.options.MTPDraftTokens != 4 {
		t.Fatalf("speculation options = %+v", cfg.options)
	}
	if err := cfg.options.Validate(); err != nil {
		t.Fatal(err)
	}
	for _, args := range [][]string{
		{"--prompt-lookup-tokens"},
		{"--prompt-lookup-tokens", "nope"},
	} {
		if _, err := parseCLI(args); err == nil {
			t.Fatalf("accepted invalid flag value: %v", args)
		}
	}
	for _, args := range [][]string{
		{"--temp", "0", "--prompt-lookup-tokens", "-1"},
		{"--temp", "0", "--prompt-lookup-tokens", "8"},
		{"--prompt-lookup-tokens", "4"},
		{"--temp", "0", "--prompt-lookup-tokens", "4", "--json-object"},
	} {
		cfg, err := parseCLI(args)
		if err != nil {
			t.Fatal(err)
		}
		if cfg.options.Validate() == nil {
			t.Fatalf("accepted invalid generation options: %v", args)
		}
	}
}

func TestParseCLIServeAndStops(t *testing.T) {
	cfg, err := parseCLI([]string{
		"m", "--serve", "127.0.0.1:8080", "--chat",
		"--system-prompt", "be nice", "--stop", "END", "--stop", "STOP", "--repl",
		"--skills-dir", "/tmp/skills", "--rag-docs", "/tmp/docs",
	})
	if err != nil {
		t.Fatalf("parseCLI: %v", err)
	}
	if cfg.serveAddr != "127.0.0.1:8080" || !cfg.chatUI || !cfg.repl {
		t.Fatalf("serve=%q chat=%v repl=%v", cfg.serveAddr, cfg.chatUI, cfg.repl)
	}
	if cfg.options.SystemPrompt != "be nice" {
		t.Fatalf("system = %q", cfg.options.SystemPrompt)
	}
	if len(cfg.options.StopSequences) != 2 || cfg.options.StopSequences[0] != "END" {
		t.Fatalf("stops = %v", cfg.options.StopSequences)
	}
	if cfg.skillsDir != "/tmp/skills" {
		t.Fatalf("skillsDir = %q", cfg.skillsDir)
	}
	if cfg.ragDocsDir != "/tmp/docs" {
		t.Fatalf("ragDocsDir = %q", cfg.ragDocsDir)
	}
}

func TestParseCLIOutOfCore(t *testing.T) {
	cfg, err := parseCLI([]string{"model.gguf", "--out-of-core"})
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.outOfCore {
		t.Fatal("--out-of-core was not recorded")
	}
}

func TestPrefaultCLIConfigAndServerReload(t *testing.T) {
	defaults, err := parseCLI([]string{"model.gguf"})
	if err != nil || defaults.prefault != gopherllm.MmapPrefaultCore {
		t.Fatalf("default CLI prefault: %v, %v", defaults.prefault, err)
	}
	for _, mode := range []string{"all", "core", "none"} {
		cfg, err := parseCLI([]string{"model.gguf", "--metal", "--prefault", mode})
		if err != nil {
			t.Fatal(err)
		}
		if got := serverModelLoadOptions(cfg); got.Prefault.String() != mode || !got.UseMetal {
			t.Fatalf("model reload lost prefill policy: %+v", got)
		}
		fromFile := cliConfig{}
		if err := applyFileConfig(&fromFile, fileConfig{Runtime: &fileRuntimeConfig{Prefault: &mode}}); err != nil {
			t.Fatal(err)
		}
		if fromFile.prefault != cfg.prefault {
			t.Fatal("config file and CLI differ")
		}
	}
	if _, err := parseCLI([]string{"model.gguf", "--prefault", "invalid"}); err == nil {
		t.Fatal("invalid prefault mode accepted")
	}
	if _, err := parseCLI([]string{"model.gguf", "--prefault"}); err == nil {
		t.Fatal("missing prefault mode accepted")
	}
	bad := "invalid"
	if err := applyFileConfig(&cliConfig{}, fileConfig{Runtime: &fileRuntimeConfig{Prefault: &bad}}); err == nil {
		t.Fatal("invalid config policy accepted")
	}
}

func TestParseCLIDeploymentModesAndAdminTokenSources(t *testing.T) {
	cfg, err := parseCLI([]string{"--serve", "127.0.0.1:8080", "--deployment", "managed", "--admin-token-file", "/run/secrets/admin"})
	if err != nil {
		t.Fatal(err)
	}
	if cfg.deploymentMode != server.DeploymentManaged || cfg.adminTokenFile != "/run/secrets/admin" {
		t.Fatalf("managed CLI config = %+v", cfg)
	}
	if _, err := parseCLI([]string{"--deployment", "browser"}); err == nil {
		t.Fatal("browser deployment without --serve was accepted")
	}
	if _, err := parseCLI([]string{"--serve", "127.0.0.1:8080", "--deployment", "not-a-mode"}); err == nil {
		t.Fatal("unknown deployment mode was accepted")
	}

	t.Setenv("GOPHERLLM_ADMIN_TOKEN", "from-environment")
	value, err := resolveAdminToken(cliConfig{})
	if err != nil || value != "from-environment" {
		t.Fatalf("environment admin token = %q, %v", value, err)
	}
	path := filepath.Join(t.TempDir(), "admin-token")
	if err := os.WriteFile(path, []byte("from-file\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	value, err = resolveAdminToken(cliConfig{adminTokenFile: path})
	if err != nil || value != "from-file" {
		t.Fatalf("file admin token = %q, %v", value, err)
	}
}

func TestServerModelLoadOptionsRetainsOnlyExplicitVisionProjector(t *testing.T) {
	explicit := serverModelLoadOptions(cliConfig{
		prepareQuant:  true,
		useMetal:      true,
		mmprojPath:    "/models/explicit-mmproj.gguf",
		mmprojPathSet: true,
	})
	if !explicit.PrepareQuantized || !explicit.UseMetal || explicit.OutOfCore || explicit.VisionProjectorPath != "/models/explicit-mmproj.gguf" {
		t.Fatalf("explicit server load options = %+v", explicit)
	}

	// Automatically discovered projectors are attached only to the initial
	// model load. Keeping no path here lets a later /models/load selection use
	// its own catalog-paired companion rather than incorrectly reusing the
	// previous model's mmproj.
	automatic := serverModelLoadOptions(cliConfig{outOfCore: true})
	if !automatic.OutOfCore || automatic.VisionProjectorPath != "" {
		t.Fatalf("automatic server load options = %+v", automatic)
	}
}

func TestParseCLITracksExplicitEmptyMMProjOverride(t *testing.T) {
	cfg, err := parseCLI([]string{"model.gguf", "--mmproj", ""})
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.mmprojPathSet || cfg.mmprojPath != "" {
		t.Fatalf("--mmproj empty override = path:%q set:%v", cfg.mmprojPath, cfg.mmprojPathSet)
	}
}

func TestParseCLICompressFlags(t *testing.T) {
	cfg, err := parseCLI([]string{"model.gguf", "--compress", "--compress-format", "Q4_K", "--compress-out", "out.gguf", "--compress-uniform"})
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.compress || cfg.compressFormat != "Q4_K" || cfg.compressOut != "out.gguf" || !cfg.compressUniform {
		t.Fatalf("compress flags not recorded correctly: %+v", cfg)
	}
}

func TestRunCompressAcceptsLowBitFormats(t *testing.T) {
	for _, format := range []string{"Q2_K", "Q3_K"} {
		cfg, err := parseCLI([]string{"model.gguf", "--compress", "--compress-format", format, "--compress-out", "out.gguf"})
		if err != nil {
			t.Fatalf("parseCLI(%s): %v", format, err)
		}
		if _, ok := gopherllm.ParseCompressFormat(cfg.compressFormat); !ok {
			t.Fatalf("%s was not accepted as a compression format", format)
		}
	}
}

func TestRunCompressRequiresOutPath(t *testing.T) {
	cfg, err := parseCLI([]string{"model.gguf", "--compress", "--compress-format", "Q4_K"})
	if err != nil {
		t.Fatal(err)
	}
	if err := runCompress("model.gguf", cfg); err == nil {
		t.Fatal("runCompress without --compress-out: want error, got nil")
	}
}

func TestRunCompressRejectsUnknownFormat(t *testing.T) {
	cfg, err := parseCLI([]string{"model.gguf", "--compress", "--compress-format", "bogus", "--compress-out", "out.gguf"})
	if err != nil {
		t.Fatal(err)
	}
	if err := runCompress("model.gguf", cfg); err == nil {
		t.Fatal("runCompress with an unsupported --compress-format: want error, got nil")
	}
}

func TestParseCLIHuggingFaceList(t *testing.T) {
	cfg, err := parseCLI([]string{"--hf-list", "bartowski/Qwen3-4B-GGUF@main", "--hf-offline"})
	if err != nil {
		t.Fatal(err)
	}
	if cfg.hfList != "bartowski/Qwen3-4B-GGUF@main" || !cfg.hfOffline {
		t.Fatalf("hf list/offline = %q/%v", cfg.hfList, cfg.hfOffline)
	}
}

func TestParseCLIHuggingFaceLocalAppCommands(t *testing.T) {
	tests := []struct {
		name       string
		args       []string
		wantServer string
		wantChat   bool
		wantRepl   bool
	}{
		{
			name:     "terminal chat",
			args:     []string{"hf:org/model:Q4_K_M@main", "--repl"},
			wantRepl: true,
		},
		{
			name:       "browser server",
			args:       []string{"hf:org/model:Q4_K_M@main", "--serve", "127.0.0.1:8080", "--chat"},
			wantServer: "127.0.0.1:8080",
			wantChat:   true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := parseCLI(tc.args)
			if err != nil {
				t.Fatal(err)
			}
			if cfg.modelSelector == nil || *cfg.modelSelector != "hf:org/model:Q4_K_M@main" {
				t.Fatalf("model selector = %v, want hf:org/model:Q4_K_M@main", cfg.modelSelector)
			}
			if cfg.serveAddr != tc.wantServer || cfg.chatUI != tc.wantChat || cfg.repl != tc.wantRepl {
				t.Fatalf("server/chat/repl = %q/%v/%v, want %q/%v/%v", cfg.serveAddr, cfg.chatUI, cfg.repl, tc.wantServer, tc.wantChat, tc.wantRepl)
			}
		})
	}
}

func TestParseCLIPrivacyReport(t *testing.T) {
	cfg, err := parseCLI([]string{"--privacy"})
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.privacyReport {
		t.Fatal("--privacy was not recorded")
	}
}

func TestParseCLIAutoFlags(t *testing.T) {
	// Each of the auto sub-flags implies --auto, so none of them can be passed
	// without actually turning tuning on.
	for _, tc := range []struct {
		args    []string
		refresh bool
		json    bool
		effort  string
	}{
		{args: []string{"m", "--auto"}},
		{args: []string{"m", "--auto-refresh"}, refresh: true},
		{args: []string{"m", "--auto-json"}, json: true},
		{args: []string{"m", "--auto-effort", "thorough"}, effort: "thorough"},
		{args: []string{"m", "--auto-effort", "quick"}, effort: "quick"},
	} {
		cfg, err := parseCLI(tc.args)
		if err != nil {
			t.Fatalf("parseCLI(%v): %v", tc.args, err)
		}
		if !cfg.autoTune {
			t.Fatalf("parseCLI(%v) did not enable auto tuning", tc.args)
		}
		if cfg.autoTuneRefresh != tc.refresh || cfg.autoTuneJSON != tc.json || cfg.autoTuneEffort != tc.effort {
			t.Fatalf("parseCLI(%v) = refresh:%v json:%v effort:%q, want %v/%v/%q",
				tc.args, cfg.autoTuneRefresh, cfg.autoTuneJSON, cfg.autoTuneEffort,
				tc.refresh, tc.json, tc.effort)
		}
	}
	// Every effort level must map to usable, non-zero calibration options.
	for _, effort := range []string{"", "quick", "balanced", "thorough"} {
		o := autoTuneOptions(effort)
		if o.Rounds < 1 || o.DecodeSteps < 1 || o.Context < 1 || o.MinGain <= 0 {
			t.Fatalf("autoTuneOptions(%q) = %+v, want usable values", effort, o)
		}
	}
	// quick deliberately skips prefill tuning: one prefill sample costs a whole
	// chunk of prompt processing.
	if autoTuneOptions("quick").TunePrefill {
		t.Fatal("quick effort should not tune prefill")
	}
	if !autoTuneOptions("balanced").TunePrefill {
		t.Fatal("balanced effort should tune prefill")
	}
}

func TestParseCLIErrors(t *testing.T) {
	cases := [][]string{
		{"--unknown-flag"},              // unknown option
		{"m", "--temp"},                 // missing value
		{"m", "--max-tokens", "xx"},     // invalid int
		{"m", "--temp", "notanum"},      // invalid float
		{"--chat"},                      // --chat without --serve
		{"m", "--auto-effort", "turbo"}, // unknown effort level
		{"m", "--auto-effort"},          // missing effort value
	}
	for _, args := range cases {
		if _, err := parseCLI(args); err == nil {
			t.Fatalf("parseCLI(%v) expected error", args)
		}
	}
}

func TestParseCLIOSCommandsFlags(t *testing.T) {
	cfg, err := parseCLI([]string{"m", "--os-commands", "whitelist", "--os-commands-allow", "ls, git ,cat"})
	if err != nil {
		t.Fatal(err)
	}
	if cfg.osCommandsPolicy != "whitelist" || cfg.osCommandsAllow != "ls, git ,cat" {
		t.Fatalf("policy=%q allow=%q", cfg.osCommandsPolicy, cfg.osCommandsAllow)
	}
}

// Absent --os-commands must leave the feature entirely unconfigured: no flag,
// no Runner, no endpoints — this is the "well-hidden by default" behavior the
// feature was built around, not merely an unset field.
func TestBuildAgentOSRunnerDisabledByDefault(t *testing.T) {
	runner, err := buildAgentOSRunner(cliConfig{})
	if err != nil {
		t.Fatal(err)
	}
	if runner != nil {
		t.Fatalf("expected a nil Runner with no --os-commands flag, got %+v", runner)
	}
}

func TestBuildAgentOSRunnerRejectsAnUnknownPolicy(t *testing.T) {
	if _, err := buildAgentOSRunner(cliConfig{osCommandsPolicy: "yolo"}); err == nil {
		t.Fatal("expected an error for an invalid policy name")
	}
}

// Whitelist with no allow-list at all would auto-approve nothing yet still
// silently enable the feature; that is more likely an operator mistake than
// an intentional deny-everything whitelist, so it is rejected up front.
func TestBuildAgentOSRunnerRequiresAnAllowListForWhitelist(t *testing.T) {
	if _, err := buildAgentOSRunner(cliConfig{osCommandsPolicy: "whitelist"}); err == nil {
		t.Fatal("expected an error for whitelist with an empty allow-list")
	}
}

func TestBuildAgentOSRunnerParsesTheAllowList(t *testing.T) {
	runner, err := buildAgentOSRunner(cliConfig{osCommandsPolicy: "whitelist", osCommandsAllow: "ls, git ,, cat"})
	if err != nil {
		t.Fatal(err)
	}
	if runner == nil || runner.Policy != agentos.PolicyWhitelist {
		t.Fatalf("runner = %+v", runner)
	}
	want := []string{"ls", "git", "cat"}
	if len(runner.Allowed) != len(want) {
		t.Fatalf("allowed = %v, want %v", runner.Allowed, want)
	}
	for i, name := range want {
		if runner.Allowed[i] != name {
			t.Fatalf("allowed[%d] = %q, want %q", i, runner.Allowed[i], name)
		}
	}
}

func TestBuildAgentOSRunnerAllowAndDenyNeedNoAllowList(t *testing.T) {
	for _, policy := range []string{"deny", "allow"} {
		runner, err := buildAgentOSRunner(cliConfig{osCommandsPolicy: policy})
		if err != nil {
			t.Fatalf("policy %q: %v", policy, err)
		}
		if runner == nil || string(runner.Policy) != policy {
			t.Fatalf("policy %q: runner = %+v", policy, runner)
		}
	}
}

func TestMinimalAndJSONCLI(t *testing.T) {
	cfg, err := parseCLI([]string{"model.gguf", "--serve", "--minimal", "--json-object", "--max-connections", "1"})
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.features.EnabledNames()) != 0 || !cfg.hfOffline || !cfg.options.JSONObject || cfg.maxConn != 1 {
		t.Fatalf("%+v", cfg)
	}
	for _, flags := range [][]string{{"--minimal", "--full"}, {"--minimal", "--chat", "--serve"}, {"--minimal", "--auto"}} {
		if _, err := parseCLI(flags); err == nil {
			t.Fatal(flags)
		}
	}
}

func TestParseCLIImageServer(t *testing.T) {
	cfg, err := parseCLI([]string{"--serve", "127.0.0.1:8080", "--chat", "--image-model-dir", "/models/qwen-image"})
	if err != nil {
		t.Fatal(err)
	}
	if cfg.imageModelDir != "/models/qwen-image" || !cfg.chatUI || cfg.modelSelector != nil {
		t.Fatalf("image server configuration: %+v", cfg)
	}
	for _, args := range [][]string{{"--image-model-dir", "x"}, {"--serve", "--deployment", "browser", "--image-model-dir", "x"}, {"--serve", "--minimal", "--image-model-dir", "x"}} {
		if _, err := parseCLI(args); err == nil {
			t.Fatalf("accepted %v", args)
		}
	}
}

func TestParseCLIClipstralServer(t *testing.T) {
	cfg, err := parseCLI([]string{"--serve", "--minimal", "--metal", "--clipstral-model", "/models/clipstral.gguf"})
	if err != nil {
		t.Fatal(err)
	}
	if cfg.clipstralModel != "/models/clipstral.gguf" || cfg.serveAddr != server.DefaultAddr || cfg.modelSelector != nil ||
		!cfg.minimal || !cfg.useMetal || !cfg.metalExplicit {
		t.Fatalf("Clipstral server configuration: %+v", cfg)
	}
	withChat, err := parseCLI([]string{"chat.gguf", "--serve", "--clipstral-model", "clipstral"})
	if err != nil || withChat.modelSelector == nil || *withChat.modelSelector != "chat.gguf" || withChat.clipstralModel != "clipstral" {
		t.Fatalf("chat and Clipstral configuration: %+v, %v", withChat, err)
	}
	for _, args := range [][]string{{"--clipstral-model"}, {"--clipstral-model", "x"}, {"--serve", "--deployment", "browser", "--clipstral-model", "x"}} {
		if _, err := parseCLI(args); err == nil {
			t.Fatalf("accepted %v", args)
		}
	}
}

func TestClipstralServeFailsOnMissingCheckpoint(t *testing.T) {
	path := filepath.Join(t.TempDir(), "missing.gguf")
	cfg, err := parseCLI([]string{"--serve", "--clipstral-model", path})
	if err != nil {
		t.Fatal(err)
	}
	err = cfg.serveWithClipstral(nil, server.ServeOptions{Context: t.Context(), Addr: "invalid listen address"})
	if !errors.Is(err, os.ErrNotExist) || !strings.Contains(err.Error(), "load Clipstral model") {
		t.Fatalf("server should validate the checkpoint before listening: %v", err)
	}
}
