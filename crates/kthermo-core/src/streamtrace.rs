//! Shared streamline integration helpers used by the heat-flux, channel-CFD and 3D Navier-Stokes
//! tracers.
//!
//! Streamlines are traced in arc-length parameterization (unit-speed direction field), so the step
//! `ds` is a physical distance regardless of local velocity / flux magnitude. The classic 4th-order
//! Runge-Kutta scheme keeps curved paths (fin wakes, buoyant plumes, conduction bends) smooth with
//! far less drift than the previous RK2 midpoint rule.

/// Normalizes `v`; returns `None` for (near-)zero or non-finite vectors.
#[inline]
pub fn unit(v: [f32; 3]) -> Option<[f32; 3]> {
    let m = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if m.is_finite() && m > 1e-12 {
        Some([v[0] / m, v[1] / m, v[2] / m])
    } else {
        None
    }
}

#[inline]
fn axpy(p: [f32; 3], d: [f32; 3], s: f32) -> [f32; 3] {
    [p[0] + d[0] * s, p[1] + d[1] * s, p[2] + d[2] * s]
}

/// One RK4 step of length `ds` along the unit direction of `field` (`sign = -1` traces upstream).
///
/// `field` returns the raw vector at a point (any magnitude) or `None` outside the valid domain.
/// Returns `None` when any stage leaves the domain or hits a stagnation point.
pub fn rk4_unit_step<F>(field: &F, p: [f32; 3], ds: f32, sign: f32) -> Option<[f32; 3]>
where
    F: Fn([f32; 3]) -> Option<[f32; 3]>,
{
    let h = ds * sign;
    let k1 = unit(field(p)?)?;
    let k2 = unit(field(axpy(p, k1, 0.5 * h))?)?;
    let k3 = unit(field(axpy(p, k2, 0.5 * h))?)?;
    let k4 = unit(field(axpy(p, k3, h))?)?;
    let d = [
        (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0,
        (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0,
        (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]) / 6.0,
    ];
    let next = axpy(p, d, h);
    (next[0].is_finite() && next[1].is_finite() && next[2].is_finite()).then_some(next)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rk4_traces_a_circle_with_tiny_radial_drift() {
        // Solid-body rotation around +Z: exact streamlines are circles.
        let field = |p: [f32; 3]| Some([-p[1], p[0], 0.0]);
        let mut p = [1.0_f32, 0.0, 0.0];
        let ds = 0.05;
        let steps = (std::f32::consts::TAU / ds).round() as usize;
        for _ in 0..steps {
            p = rk4_unit_step(&field, p, ds, 1.0).unwrap();
        }
        let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
        assert!((r - 1.0).abs() < 1e-4, "radial drift too large: r = {r}");
        // Upstream tracing reverses direction
        let back = rk4_unit_step(&field, [1.0, 0.0, 0.0], ds, -1.0).unwrap();
        assert!(back[1] < 0.0);
        // Stagnation / out-of-domain stops cleanly
        assert!(rk4_unit_step(&|_| Some([0.0, 0.0, 0.0]), p, ds, 1.0).is_none());
        assert!(rk4_unit_step(&|_: [f32; 3]| None, p, ds, 1.0).is_none());
    }
}
