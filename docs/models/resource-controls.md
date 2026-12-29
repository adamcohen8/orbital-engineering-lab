# Thermal operating limits and resource-load controls

OEL can optionally associate a named electrical load with a thermal node. The
resource owner evaluates the policy at deterministic control ticks and applies
the resulting load to the next accepted interval. A control decision never
rewrites energy already served.

Controlled loads run on the default Rust resource backend. Set
`numeric_backend: python` in the resource specification to use the Python
reference implementation. Existing power and thermal specifications remain
unchanged when `controlled_loads` is absent.

```yaml
power:
  enabled: true
  baseline_load_w: 12
  controlled_loads:
    - id: payload
      baseline_load_w: 20
      priority: 10
      heat_fraction: 1.0
      heat_node_id: payload
      thermal_control:
        node_id: payload
        maximum_temperature_k: 340
        restart_temperature_k: 315
        response: suspend
        tick_s: 1.0
        heater_load_w: 5
        heater_on_below_k: 290
```

`power.loads` is accepted as an input alias. The normalized configuration uses
`controlled_loads` and retains the order of declarations. A load schedule may
be supplied as `load_schedule` with `{time_s, load_w}` entries. Its nominal
load is multiplied by the active control fraction before power allocation.
`heat_node_id` selects the thermal-network node that receives the load's
served heat. It defaults to the network's declared `load_node`.

Housekeeping receives power first. The remaining power goes to higher
integer priorities first. The baseline has priority zero. A controlled
load defaults to zero and its heater inherits its priority. At equal
priority, the baseline comes first, then loads in declaration order,
then heaters in the same order.

The response can be one of the following.

- `monitor` records a threshold excursion while leaving the load enabled.
- `throttle` applies `throttle_fraction` while the node is above its restart
  threshold.
- `suspend` withholds the load until the node cools to
  `restart_temperature_k`.

`maximum_temperature_k` is the trip limit. The restart limit must not exceed
it. A control with no network node uses the scalar thermal node. A heater
requires both `heater_load_w` and `heater_on_below_k`. Heater power is served
through the same battery and reserve limits as every other load. Only served
heater power enters the thermal balance.

The resource owner splits intervals at load-schedule boundaries, control ticks
and the configured resource timestep. It records the exact accepted interval
rates and a threshold-crossing bracket when a limit is crossed between ticks.
The next interval applies the selected response. A crossing between output
samples remains visible through the control state and event timing fields.

Resource rows retain separate quantities for every controlled load.

| Quantity | Meaning |
| --- | --- |
| `resource_load.<id>.nominal_load_w` | Requested load before protection |
| `resource_load.<id>.load_demand_w` | Load remaining after protection |
| `resource_load.<id>.load_served_w` | Power actually delivered |
| `resource_load.<id>.unmet_load_w` | Enabled demand that lacked power |
| `resource_load.<id>.withheld_load_w` | Demand withheld by protection |
| `resource_load.<id>.*_energy_j` | Interval-integrated requested, enabled, served, unmet and withheld energy |

Control rows use `resource_control.<id>.*`. The numeric event code is `1` for
trip and `2` for restart. `trip_count`, `restart_count`, the active fraction,
peak temperature and crossing time remain in the saved state. `resource_events`
also carries a deterministic sparse event log. A thermal-limit event's event
time is the controller action time, while `detail_json.threshold_time_s`
retains the physical crossing time. A short excursion that clears before the
next controller tick remains a `thermal_excursion` event without a protective
action. Heater rows use
`resource_control.heater.<id>.*` and include requested and served power and
energy. These fields describe modeled component behavior. They do not qualify
a payload or establish thermal survivability outside the declared model.

For both satellites and rockets, the runtime `resource_loads` table reports
power in watts over each interval and running energy totals in joules. Read
the last row for each object and load to obtain its totals. To check the
served energy independently, sum `served_w * (time_s - interval_start_s)`.

The thermal network routes a named load's heat to `heat_node_id`, defaulting
to `load_node`. Heater heat is routed to its declared `heater_node_id`. Battery,
conversion and housekeeping losses remain separate balance terms. A heater
that cannot be served produces no heat.
