package main

import (
	"bytes"
	"slices"
	"testing"
)

func TestOutputChoiceConfigAndFlags(t *testing.T) {
	path := writeTestConfig(t, `{"version":1,"generation":{"output_choices":["a","b"]}}`)
	cfg, err := parseCLI([]string{"--config", path})
	if err != nil || !slices.Equal(cfg.options.OutputChoices, []string{"a", "b"}) {
		t.Fatalf("config choices = %q, err = %v", cfg.options.OutputChoices, err)
	}

	want := []string{"ja, sicher", " nein", "später"}
	cfg, err = parseCLI([]string{"--output-choice", want[0], "--config", path, "--output-choice", want[1], "--output-choice", want[2]})
	if err != nil || !slices.Equal(cfg.options.OutputChoices, want) {
		t.Fatalf("flag choices = %q, err = %v", cfg.options.OutputChoices, err)
	}
	var out bytes.Buffer
	if err := writeEffectiveConfig(&out, cfg); err != nil {
		t.Fatal(err)
	}
	again, err := parseCLI([]string{"--config", writeTestConfig(t, out.String())})
	if err != nil || !slices.Equal(again.options.OutputChoices, want) {
		t.Fatalf("round trip = %q, err = %v", again.options.OutputChoices, err)
	}
}

func TestOutputChoiceConflicts(t *testing.T) {
	empty := writeTestConfig(t, `{"version":1,"generation":{"output_choices":[]}}`)
	for _, args := range [][]string{
		{"--config", empty},
		{"--output-choice"},
		{"--output-choice", ""},
		{"--output-choice", "yes", "--output-choice", "yes"},
		{"--output-choice", "yes", "--stop", "s"},
		{"--output-choice", "yes", "--json-object"},
		{"--output-choice", "yes", "--skills-dir", "skills"},
	} {
		cfg, err := parseCLI(args)
		if err == nil && cfg.options.Validate() == nil {
			t.Errorf("accepted %q", args)
		}
	}
}
