package speech

import "testing"

func TestWakePhraseSeparatesSentencesAndCompounds(t *testing.T) {
	for _, tc := range []struct {
		phrase, transcript, command string
		matched                     bool
	}{
		{"Hallo Computer", "„Hallo, Computer.“ Schalte das Licht ein.", "Schalte das Licht ein.", true},
		{"Hallo Computer", "Hallo-Computer! Schalte das Licht ein.", "Schalte das Licht ein.", true},
		{"Hallo Computer", "Hallo. Computer sind nützlich.", "", false},
		{"Hallo Computer", "Hallo? Computer sind nützlich.", "", false},
		{"Hallo Computer", "Hallo。Computer sind nützlich.", "", false},
		{"Hallo Computer", "Hallo\nComputer sind nützlich.", "", false},
		{"Hallo Computer", "Hallo_Computer", "", false},
		{"Computer", "Computer-Spiel starten.", "", false},
		{"Computer", "Computer‑Spiel starten.", "", false},
		{"Computer", "Computer’s memory.", "", false},
		{"Computer", "Computer_init", "", false},
		{"Computer", "'Computer' — Licht an.", "Licht an.", true},
		{"Computer", "Computer — Licht an.", "Licht an.", true},
		{"Computer", "Computer!", "", true},
		{"Computer 2", "Computer 2.0 wird gestartet.", "", false},
		{"Computer 2", "Computer 2,0 wird gestartet.", "", false},
	} {
		phrase, err := ParseWakePhrase(tc.phrase)
		if err != nil {
			t.Fatalf("parse %q: %v", tc.phrase, err)
		}
		if command, matched := phrase.Match(tc.transcript); command != tc.command || matched != tc.matched {
			t.Errorf("%q in %q: got %q/%v, want %q/%v", tc.phrase, tc.transcript, command, matched, tc.command, tc.matched)
		}
	}
}

func TestWakePhraseCanonicalUnicode(t *testing.T) {
	// Canonical normalization applies only to wake words. The command keeps
	// the code points supplied by the recognizer.
	const command = "O\u0308ffne das Café."
	for _, tc := range []struct {
		phrase, spoken string
		matched        bool
	}{
		{"Café", "CAFE\u0301", true},
		{"CAFE\u0301", "Café", true},
		{"Cafe", "Cafe\u0301", false},
		{"Café", "Cafe", false},
	} {
		phrase, err := ParseWakePhrase(tc.phrase)
		if err != nil {
			t.Fatalf("parse %q: %v", tc.phrase, err)
		}
		want := ""
		if tc.matched {
			want = command
		}
		if got, matched := phrase.Match(tc.spoken + ", " + command); got != want || matched != tc.matched {
			t.Errorf("%q in %q: got %q/%v, want %q/%v", tc.phrase, tc.spoken, got, matched, want, tc.matched)
		}
	}
	if _, err := ParseWakePhrase("\u0301Cafe"); err == nil {
		t.Fatal("an unattached combining mark was accepted")
	}
}
