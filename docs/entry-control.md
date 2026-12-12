# Entry control study interface

`sim.flight_software.entry_control` provides a deterministic bounded allocator
for lifting-body entry studies. It is intended for replay, sensitivity and
architecture experiments. It is not a flight-qualified guidance or control
implementation.

`EntryControl.step` accepts measured or prescribed attitude, angular rate and mass, a desired body-from-navigation
attitude matrix, a desired body angular rate, aerodynamic loads, an inertial
main-thrust request, the step duration, dry mass and inertia. It returns an
`EntryDemand` and a telemetry mapping.

The controller applies controls in this order.

1. Attitude error is converted to a body-frame short-arc torque demand.
2. Aerodynamic effectors receive the demand through the supplied 3 × 3 torque
   Jacobian. Position and rate limits are enforced.
3. The limited main-engine gimbal is converted into the realized inertial
   force. A configurable engine position is used to calculate `r × F` torque.
4. Reaction-control torque compensates aerodynamic torque, engine-arm torque,
   and the remaining attitude demand. RCS propellant is included in total mass
   flow.
5. Main-engine firing is inhibited when realized thrust points outside the
   declared pointing gate. The result is exposed through
   `pointing_gate_ok` and `burn_inhibited_pointing`.

The returned command places the realized force and mass flow in
`mode_flags['physical_force_eci_n']` and `mode_flags['mass_flow_kg_s']`.
`mode_flags['surface_rad']` carries the delivered aerodynamic-effector
commands. The command's `torque_body_nm` includes both RCS and engine-arm torque. Vehicle dynamics
must apply aerodynamic surface torque exactly once from the delivered surface
state.

The default limits describe a generic illustrative study vehicle. They are
explicit assumptions. A mission configuration should override them and retain
the values in its evidence manifest. The controller accepts a 0.5 s step for
powered or high-load phases and longer coast steps, subject to the caller's
mechanical and thermal integration limits.

The corresponding tests cover short-arc attitude signs, surface allocation,
rate and angle limits, engine-arm torque compensation, RCS propellant use,
dry-mass cut-off, malformed rotations, and pointing-gate inhibition.


The illustrative atmospheric adapter prescribes exact navigation. It passes
only the required observation fields to the controller and translates the
returned `EntryDemand` into a simulation command. The recovery law receives
position, velocity and mass. Neither example establishes sensor or navigation
accuracy.
