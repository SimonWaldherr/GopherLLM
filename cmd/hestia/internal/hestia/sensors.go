package hestia

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/SimonWaldherr/GopherLLM/cmd/hestia/internal/hestia/adapters"
)

type Reading struct {
	Time  int64
	Value float64
}
type Series struct {
	Label, Unit string
	Points      []Reading
}

func sensorPlan(x, room string) (Proposal, bool) {
	q := Proposal{Intent: IntentSensor, Action: "read"}
	switch {
	case strings.Contains(x, "window") || strings.Contains(x, "fenster") || strings.Contains(x, "garage door") || strings.Contains(x, "garagentor"):
		q.TargetPhrase = "contact"
		if strings.Contains(x, "last opened") || strings.Contains(x, "zuletzt") {
			q.Action = "opened"
			if strings.Contains(x, "garage") {
				q.RoomPhrase = "garage"
			}
		}
	case strings.Contains(x, "strom") || strings.Contains(x, "electricity") || strings.Contains(x, "energy"):
		q.TargetPhrase = "energy"
		if strings.Contains(x, "yesterday") || strings.Contains(x, "gestern") {
			q.Action = "yesterday"
		} else if strings.Contains(x, "today") || strings.Contains(x, "heute") {
			q.Action = "today"
		}
	case strings.Contains(x, "humidity") || strings.Contains(x, "feucht"):
		q.TargetPhrase = "humidity"
		q.RoomPhrase = room
	case strings.Contains(x, "temperatur") || strings.Contains(x, "warm"):
		q.TargetPhrase = "temperature"
		q.RoomPhrase = room
		if strings.Contains(x, "last night") || strings.Contains(x, "letzte nacht") {
			q.Action = "min"
		}
		if strings.Contains(x, "since this morning") || strings.Contains(x, "seit heute morgen") {
			q.Action = "change"
			if strings.Contains(x, "living room") {
				q.RoomPhrase = "living room"
			}
		}
	case strings.Contains(x, "power usage") || strings.Contains(x, "leistung"):
		q.TargetPhrase = "power"
	default:
		return Proposal{}, false
	}
	if m := sensorRoom.FindStringSubmatch(x); m != nil {
		q.RoomPhrase = m[1]
	}
	return q, true
}
func (a *App) answerSensor(ctx context.Context, t *Turn, q Proposal) {
	en := english(ctx, t)
	t.Status = TurnCompleted
	var lines []string
	for _, d := range a.Inventory.Devices {
		if d.Kind != q.TargetPhrase || !d.roomMatches(q.RoomPhrase) {
			continue
		}
		value := "unavailable"
		if !en {
			value = "nicht verfügbar"
		}
		if q.Action == "read" {
			if st, e := a.Adapter.State(ctx, d.ID); e == nil {
				value = fmt.Sprint(st["value"])
			}
		} else {
			line := Series{Label: d.Room + " · " + d.Name}
			if v, e := a.history(ctx, d, q.Action, time.Now(), &line); e == nil {
				value = v
				if len(line.Points) > 1 && len(t.Series) < 8 {
					t.Series = append(t.Series, line)
				}
			}
		}
		lines = append(lines, d.Room+" · "+d.Name+" "+value)
	}
	if len(lines) == 0 {
		t.Result = "Keine passenden Messwerte."
		if en {
			t.Result = "No matching readings."
		}
	} else {
		t.Result = strings.Join(lines, "\n")
	}
	a.journal(t.ConversationID, t.ID, "sensor.read", map[string]any{"count": len(lines)})
}
func (a *App) history(ctx context.Context, d Device, op string, now time.Time, line *Series) (string, error) {
	missing := errors.New("insufficient history")
	o, id := a.point(d.ID)
	if o == nil && !strings.HasPrefix(d.ID, "sim:") {
		return "", missing
	}
	midnight := time.Date(now.Year(), now.Month(), now.Day(), 0, 0, 0, 0, now.Location())
	start, end := midnight, now
	morning := time.Date(now.Year(), now.Month(), now.Day(), 6, 0, 0, 0, now.Location())
	switch op {
	case "yesterday":
		start = midnight.AddDate(0, 0, -1)
		end = midnight
	case "min":
		start = time.Date(now.Year(), now.Month(), now.Day()-1, 22, 0, 0, 0, now.Location())
		if morning.Before(end) {
			end = morning
		}
	case "change":
		start = morning
	case "opened":
		start = now.AddDate(0, 0, -30)
	}
	if !start.Before(end) {
		return "", missing
	}
	if o == nil {
		if d.Kind != "energy" && d.Kind != "temperature" {
			return "", missing
		}
		// A deterministic daily profile anchored to the simulator's live value.
		st, e := a.Adapter.State(ctx, d.ID)
		if e != nil {
			return "", e
		}
		current, ok := st["number"].(float64)
		if !ok {
			return "", missing
		}
		line.Unit = st["unit"].(string)
		for n := 0; n <= 24; n++ {
			at := start.Add(end.Sub(start) * time.Duration(n) / 24)
			v := current - now.Sub(at).Hours()*0.45
			if d.Kind == "temperature" {
				v = current - float64(24-n)/12
			}
			line.Points = append(line.Points, Reading{at.UnixMilli(), v})
		}
		if op == "min" {
			return fmt.Sprintf("%.1f °C", line.Points[0].Value), nil
		}
		if op == "change" {
			return "+2.0 °C", nil
		}
		return fmt.Sprintf("%.3f kWh", line.Points[24].Value-line.Points[0].Value), nil
	}
	data, e := o.History(ctx, id, start, end)
	if e != nil {
		return "", e
	}
	slices.SortFunc(data, func(i, j adapters.Sample) int { return cmp.Compare(i.Time, j.Time) })
	var first, last, low float64
	var count int
	var opened time.Time
	closed := false
	var firstAt, lastAt time.Time
	for i, p := range data {
		at := time.UnixMilli(p.Time)
		if at.Before(start) || at.After(end) {
			continue
		}
		st, e := o.SampleState(id, p.State)
		if e != nil {
			return "", e
		}
		if op == "opened" {
			if closed && st["open"] == true {
				opened = at
			}
			closed = st["open"] == false
			continue
		}
		v, ok := st["number"].(float64)
		if !ok {
			return "", missing
		}
		if i%max(1, (len(data)+95)/96) == 0 || i == len(data)-1 {
			line.Unit, _ = st["unit"].(string)
			line.Points = append(line.Points, Reading{p.Time, v})
		}
		lastAt = at
		if count == 0 {
			firstAt = at
			first = v
			low = v
		} else if d.Kind == "energy" && v < last {
			return "", missing
		}
		low = min(low, v)
		last = v
		count++
	}
	if !opened.IsZero() {
		return opened.Format("2006-01-02 15:04"), nil
	}
	if op == "min" && count > 0 {
		return fmt.Sprintf("%.1f °C", low), nil
	}
	if count < 2 || firstAt.Sub(start) > 15*time.Minute || end.Sub(lastAt) > 15*time.Minute {
		return "", missing
	}
	if op == "change" {
		return fmt.Sprintf("%+.1f °C", last-first), nil
	}
	return fmt.Sprintf("%.3f kWh", last-first), nil
}
