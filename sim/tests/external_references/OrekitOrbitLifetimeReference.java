import java.io.PrintWriter;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;

import org.hipparchus.CalculusFieldElement;
import org.hipparchus.geometry.euclidean.threed.Rotation;
import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.hipparchus.ode.events.Action;
import org.hipparchus.ode.nonstiff.DormandPrince853Integrator;
import org.orekit.bodies.OneAxisEllipsoid;
import org.orekit.forces.drag.DragForce;
import org.orekit.forces.drag.IsotropicDrag;
import org.orekit.forces.gravity.J2OnlyPerturbation;
import org.orekit.frames.FieldTransform;
import org.orekit.frames.Frame;
import org.orekit.frames.FramesFactory;
import org.orekit.frames.Transform;
import org.orekit.frames.TransformProvider;
import org.orekit.models.earth.atmosphere.SimpleExponentialAtmosphere;
import org.orekit.orbits.CartesianOrbit;
import org.orekit.orbits.OrbitType;
import org.orekit.propagation.BoundedPropagator;
import org.orekit.propagation.EphemerisGenerator;
import org.orekit.propagation.SpacecraftState;
import org.orekit.propagation.events.AltitudeDetector;
import org.orekit.propagation.numerical.NumericalPropagator;
import org.orekit.time.AbsoluteDate;
import org.orekit.time.FieldAbsoluteDate;
import org.orekit.utils.PVCoordinates;

/** Independent SI propagation for the public low-orbit decay example. No Orekit data needed. */
public final class OrekitOrbitLifetimeReference {
    private static final double MU = 3.986004415e14;
    private static final double RADIUS = 6378137.0;
    private static final Frame ECI = FramesFactory.getGCRF();
    // Only elapsed time enters this autonomous, axisymmetric model.
    private static final AbsoluteDate START = AbsoluteDate.J2000_EPOCH;

    private static OneAxisEllipsoid rotatingSphere() {
        final Transform initial = new Transform(START, Rotation.IDENTITY,
                                               new Vector3D(0, 0, 7.2921159e-5));
        final TransformProvider spin = new TransformProvider() {
            public Transform getTransform(AbsoluteDate date) {
                return initial.shiftedBy(date.durationFrom(START));
            }
            public <T extends CalculusFieldElement<T>> FieldTransform<T> getTransform(FieldAbsoluteDate<T> date) {
                return new FieldTransform<T>(date.getField(), initial).shiftedBy(date.durationFrom(START));
            }
        };
        return new OneAxisEllipsoid(RADIUS, 0, new Frame(ECI, spin, "uniform spin"));
    }

    public static void main(String[] args) throws Exception {
        final double maxStep = Double.parseDouble(args[1]);
        try (PrintWriter out = new PrintWriter(args[0], "UTF-8")) {
            out.print("case,kind,time_s,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s,a_m,density_kg_m3\n");
            run(out, maxStep, "decay", 1e-9, false, 7200);
            run(out, maxStep, "j2", 2e-10, true, 43200);
            run(out, maxStep, "low_density", 1e-12, false, 7200);
            if (out.checkError()) {
                throw new IllegalStateException("Reference write failed");
            }
        }
    }

    private static void run(PrintWriter out, double maxStep, String label,
                            double rho, boolean j2, double horizon) {
        final PVCoordinates initial = new PVCoordinates(
            new Vector3D(800958.9366233281, 4377520.407717024, 4844343.738075695),
            new Vector3D(-7439.28435247673, -947.8175979281773, 2086.4853339117673));
        final OneAxisEllipsoid earth = rotatingSphere();
        final SimpleExponentialAtmosphere air = new SimpleExponentialAtmosphere(earth, rho, 200000, 30000);
        final NumericalPropagator p = new NumericalPropagator(
            new DormandPrince853Integrator(1e-5, maxStep, 1e-10, 2e-13));
        p.setOrbitType(OrbitType.CARTESIAN);
        p.setInitialState(new SpacecraftState(new CartesianOrbit(initial, ECI, START, MU)).withMass(100));
        p.addForceModel(new DragForce(air, new IsotropicDrag(10, 2.2)));
        if (j2) {
            p.addForceModel(new J2OnlyPerturbation(MU, RADIUS, 1.08262668e-3, ECI));
        }

        final Map<String, SpacecraftState> crossings = new LinkedHashMap<>();
        final String[] names = {"warning", "disposal", "reentry"};
        final double[] heights = {190000, 150000, 120000};
        for (int i = 0; i < heights.length; i++) {
            final String name = names[i];
            p.addEventDetector(new AltitudeDetector(10, 1e-9, heights[i], earth)
                .withHandler((state, detector, increasing) -> {
                    if (!increasing) {
                        crossings.putIfAbsent(name, state);
                        if ("reentry".equals(name)) {
                            return Action.STOP;
                        }
                    }
                    return Action.CONTINUE;
                }));
        }

        final EphemerisGenerator generator = p.getEphemerisGenerator();
        final SpacecraftState end = p.propagate(START.shiftedBy(horizon));
        final BoundedPropagator arc = generator.getGeneratedEphemeris();
        for (double t = 0; t < end.getDate().durationFrom(START); t += 300) {
            write(out, label, "sample", arc.propagate(START.shiftedBy(t)), air);
        }
        if (!crossings.containsKey("reentry")) {
            write(out, label, "sample", end, air);
        }
        crossings.forEach((name, state) -> write(out, label, name, state, air));
    }

    private static void write(PrintWriter out, String label, String kind, SpacecraftState state,
                              SimpleExponentialAtmosphere air) {
        final Vector3D r = state.getPosition();
        final Vector3D v = state.getVelocity();
        out.printf(Locale.ROOT, "%s,%s,%.12f,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g\n",
                   label, kind, state.getDate().durationFrom(START),
                   r.getX(), r.getY(), r.getZ(), v.getX(), v.getY(), v.getZ(),
                   state.getOrbit().getA(), air.getDensity(state.getDate(), r, ECI));
    }
}
