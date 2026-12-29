package hestia

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/SimonWaldherr/GopherLLM/cmd/hestia/internal/hestia/adapters"
)

type route struct {
	backend adapters.Adapter
	id      string
}
type home struct {
	routes   map[string]route
	entities []adapters.Entity
}

func (h *home) Inventory(context.Context) ([]adapters.Entity, error) {
	return append([]adapters.Entity(nil), h.entities...), nil
}
func (h *home) State(ctx context.Context, id string) (adapters.State, error) {
	r, ok := h.routes[id]
	if !ok {
		return nil, errors.New("unknown device")
	}
	return r.backend.State(ctx, r.id)
}
func (h *home) Apply(ctx context.Context, id, action string, args map[string]any) error {
	r, ok := h.routes[id]
	if !ok {
		return errors.New("unknown device")
	}
	return r.backend.Apply(ctx, r.id, action, args)
}
func (a *App) point(id string) (*adapters.OpenHAB, string) {
	if h, ok := a.Adapter.(*home); ok {
		r := h.routes[id]
		o, _ := r.backend.(*adapters.OpenHAB)
		return o, r.id
	}
	return nil, ""
}
func openHome(ctx context.Context, c Config, token string) (adapters.Adapter, Inventory, *adapters.OpenHAB, error) {
	h := &home{routes: map[string]route{}}
	var inv Inventory
	add := func(prefix string, b adapters.Adapter) error {
		entities, e := b.Inventory(ctx)
		if e != nil {
			return e
		}
		for _, i := range entities {
			id := prefix + i.ID
			d := Device{ID: id, Room: i.Room, Name: i.Name, Kind: i.Kind, Sensitive: slices.Contains(c.Sensitive, id)}
			if prefix == "sim:" && d.Kind != "light" && d.Kind != "thermostat" && d.Kind != "shutter" {
				d.ReadOnly = true
			}
			if o, ok := b.(*adapters.OpenHAB); ok {
				s := o.Selection(i.ID)
				d.ReadOnly = !s.Control
				d.Sensitive = d.Sensitive || s.Sensitive
				d.Aliases = s.Aliases
				d.Description = s.Description
			}
			for alias, room := range c.RoomAliases {
				if strings.EqualFold(room, i.Room) {
					d.RoomAliases = append(d.RoomAliases, alias)
				}
			}
			h.routes[id] = route{b, i.ID}
			i.ID = id
			h.entities = append(h.entities, i)
			inv.Devices = append(inv.Devices, d)
		}
		return nil
	}
	if c.HomeAssistant.Endpoint != "" {
		b, e := adapters.NewHomeAssistant(c.HomeAssistant.Endpoint, token, c.HomeAssistant.Lights)
		if e != nil {
			return nil, inv, nil, e
		}
		if e = add("ha:", b); e != nil {
			return nil, inv, nil, e
		}
	}
	var o *adapters.OpenHAB
	if c.OpenHAB.Endpoint != "" {
		var e error
		o, e = adapters.NewOpenHAB(ctx, c.OpenHAB, c.OpenToken)
		if e != nil {
			return nil, inv, nil, e
		}
		if e = add("oh:", o); e != nil {
			return nil, inv, nil, e
		}
	} else if len(c.OpenHAB.Items) > 0 {
		return nil, inv, nil, errors.New("openHAB origin missing")
	}
	if c.Simulator || c.HomeAssistant.Endpoint == "" && o == nil {
		sim, _, e := openDevices(ctx, HomeConfig{}, "")
		if e != nil {
			return nil, inv, nil, e
		}
		if e = add("sim:", sim); e != nil {
			return nil, inv, nil, e
		}
	}
	// Operators can explicitly collapse bridges exposing the same physical
	// device. No command fan-out, automatic fallback or guessing by label.
	for secondary, primary := range c.Mirrors {
		if _, chain := c.Mirrors[primary]; chain || h.routes[secondary].backend == nil || h.routes[primary].backend == nil {
			return nil, inv, nil, fmt.Errorf("invalid device mirror %q", secondary)
		}
		var from, to Device
		for _, d := range inv.Devices {
			if d.ID == secondary {
				from = d
			}
			if d.ID == primary {
				to = d
			}
		}
		if from.Kind != to.Kind {
			return nil, inv, nil, fmt.Errorf("incompatible device mirror %q", secondary)
		}
		for i, d := range inv.Devices {
			if d.ID == primary {
				inv.Devices[i].Aliases = append(inv.Devices[i].Aliases, from.Name)
				inv.Devices[i].Sensitive = from.Sensitive || to.Sensitive
			}
		}
		delete(h.routes, secondary)
	}
	inv.Devices = slices.DeleteFunc(inv.Devices, func(d Device) bool { return h.routes[d.ID].backend == nil })
	h.entities = slices.DeleteFunc(h.entities, func(i adapters.Entity) bool { return h.routes[i.ID].backend == nil })
	return h, inv, o, nil
}
func (a *App) Dashboard(ctx context.Context) []Device {
	return a.dashboard(ctx, true)
}

func (a *App) dashboard(ctx context.Context, allowCached bool) []Device {
	out := append([]Device{}, a.Inventory.Devices...)
	for n, d := range out {
		if ctx.Err() != nil {
			break
		}
		at := time.Now()
		var e error
		if o, id := a.point(d.ID); allowCached && o != nil {
			d.State, at, e = o.Recent(ctx, id)
		} else {
			d.State, e = a.Adapter.State(ctx, d.ID)
		}
		if e == nil {
			d.StateAt = at.Format(time.RFC3339)
			d.StateSrc = "reported"
		} else {
			d.StateSrc = "unavailable"
		}
		out[n] = d
	}
	return out
}
