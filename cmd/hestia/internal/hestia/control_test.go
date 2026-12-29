package hestia

import (
	"context"
	"testing"
)

func TestControlDevice(t *testing.T) {
	a := demo(t)
	ctx := t.Context()
	const id = "sim:light_kitchen"
	for i := range a.Inventory.Devices {
		d := &a.Inventory.Devices[i]
		d.Name = "Lamp"
		d.Sensitive = d.ID == id
	}
	for _, bad := range []struct {
		id, action string
		value      int
	}{
		{"Lamp", "set_power", 1},
		{id, "toggle", 1},
		{id, "set_power", 2},
		{id, "set_brightness", -1},
		{id, "set_brightness", 101},
	} {
		if _, err := a.ControlDevice(ctx, "desk", bad.id, bad.action, bad.value); err == nil {
			t.Errorf("accepted %+v", bad)
		}
	}
	remoteCtx := context.WithValue(ctx, sessionKey{}, session{Control: true})
	if _, err := a.ControlDevice(remoteCtx, "desk", id, "set_power", 1); err == nil {
		t.Fatal("accepted remote selection")
	}
	turn, err := a.ControlDevice(ctx, "desk", id, "set_power", 1)
	if err != nil || turn.Status != TurnClarifying || len(turn.Candidates) != 1 || turn.Candidates[0].ID != id {
		t.Fatalf("confirmation: %+v, %v", turn, err)
	}
	state, err := a.Adapter.State(ctx, id)
	if err != nil || state["power"] != false {
		t.Fatalf("before confirmation: %v, %v", state, err)
	}
	turn, err = a.Confirm(ctx, turn.ID, id)
	if err != nil || turn.Status != TurnCompleted || turn.ResolvedTarget.ID != id || turn.ResolvedTarget.State["power"] != true {
		t.Fatalf("after confirmation: %+v, %v", turn, err)
	}
}
