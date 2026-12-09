//! Polarization conversions and the (correlation format, output Stokes)
//! dispatch table. Mirrors DDFacet/Gridder/Stokes.h and the dispatch in
//! GridderSmearPols.cc, including the Phase-1 IU fix.

use num_complex::Complex64;

pub const STOKES_LOOKUP: [&str; 13] = [
    "undef", "I", "Q", "U", "V", "RR", "RL", "LR", "LL", "XX", "XY", "YX", "YY",
];

/// The input correlation formats the backend accepts.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CorrFormat {
    /// XX XY YX YY
    Linear4,
    /// RR RL LR LL
    Circ4,
    /// XX YY
    Linear2,
    /// RR LL
    Circ2,
    /// I
    Single,
}

/// The output Stokes selections the backend accepts.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[allow(clippy::upper_case_acronyms)] // Stokes selections, named like IQ/QU beside them
pub enum OutStokes {
    I,
    Q,
    U,
    V,
    IQ,
    IU,
    IV,
    QU,
    IQU,
    IQUV,
}

impl OutStokes {
    pub fn n_pol(&self) -> usize {
        match self {
            OutStokes::I | OutStokes::Q | OutStokes::U | OutStokes::V => 1,
            OutStokes::IQ | OutStokes::IU | OutStokes::IV | OutStokes::QU => 2,
            OutStokes::IQU => 3,
            OutStokes::IQUV => 4,
        }
    }
}

/// Validate MS correlation ids the way pyGridderWPol does: each must be one
/// of RR..YY (5..=12) or single-corr I (1).
pub fn validate_corr_ids(ids: &[u16]) -> Result<(), String> {
    for &id in ids {
        if !(5..=12).contains(&id) && id != 1 {
            return Err(
                "Only accepts I,RR,RL,LR,LL,XX,XY,YX,YY as correlation input type"
                    .to_string(),
            );
        }
    }
    Ok(())
}

/// Validate output Stokes ids: each must be 1..=4 (I,Q,U,V).
pub fn validate_pol_ids(ids: &[u16]) -> Result<(), String> {
    for &id in ids {
        if !(1..=4).contains(&id) {
            return Err("Only accepts I,Q,U,V as polarization output type".to_string());
        }
    }
    Ok(())
}

fn format_from_names(names: &[&str]) -> Result<CorrFormat, String> {
    match names {
        ["XX", "XY", "YX", "YY"] => Ok(CorrFormat::Linear4),
        ["RR", "RL", "LR", "LL"] => Ok(CorrFormat::Circ4),
        ["XX", "YY"] => Ok(CorrFormat::Linear2),
        ["RR", "LL"] => Ok(CorrFormat::Circ2),
        ["I"] => Ok(CorrFormat::Single),
        _ => Err(
            "Cannot convert input correlations to desired output Stokes parameters."
                .to_string(),
        ),
    }
}

fn out_from_names(names: &[&str]) -> Result<OutStokes, String> {
    match names {
        ["I"] => Ok(OutStokes::I),
        ["Q"] => Ok(OutStokes::Q),
        ["U"] => Ok(OutStokes::U),
        ["V"] => Ok(OutStokes::V),
        ["I", "Q"] => Ok(OutStokes::IQ),
        ["I", "U"] => Ok(OutStokes::IU),
        ["I", "V"] => Ok(OutStokes::IV),
        ["Q", "U"] => Ok(OutStokes::QU),
        ["I", "Q", "U"] => Ok(OutStokes::IQU),
        ["I", "Q", "U", "V"] => Ok(OutStokes::IQUV),
        _ => Err(
            "Cannot convert input correlations to desired output Stokes parameters."
                .to_string(),
        ),
    }
}

pub fn corr_format_from_ids(ids: &[u16]) -> Result<CorrFormat, String> {
    validate_corr_ids(ids)?;
    let names: Vec<&str> = ids.iter().map(|&i| STOKES_LOOKUP[i as usize]).collect();
    format_from_names(&names)
}

/// Format lookup used by the degridder (ids already validated).
pub fn format_from_names_pub(names: &[&str]) -> Result<CorrFormat, String> {
    format_from_names(names)
}

pub fn out_stokes_from_ids(ids: &[u16]) -> Result<OutStokes, String> {
    validate_pol_ids(ids)?;
    let names: Vec<&str> = ids.iter().map(|&i| STOKES_LOOKUP[i as usize]).collect();
    out_from_names(&names)
}

/// The dispatch table of GridderSmearPols.cc, reproduced exactly (including
/// its gaps: e.g. Circ2 only supports I and IV).
pub fn supported(corr: CorrFormat, out: OutStokes) -> bool {
    use CorrFormat as C;
    use OutStokes as O;
    matches!(
        (corr, out),
        (C::Linear4, O::I)
        | (C::Linear4, O::Q)
        | (C::Linear4, O::U)
        | (C::Linear4, O::V)
        | (C::Linear4, O::IQ)
        | (C::Linear4, O::IU)
        | (C::Linear4, O::IV)
        | (C::Linear4, O::QU)
        | (C::Linear4, O::IQU)
        | (C::Linear4, O::IQUV)
        | (C::Circ4, O::I)
        | (C::Circ4, O::IQ)
        | (C::Circ4, O::IU)
        | (C::Circ4, O::IV)
        | (C::Circ4, O::QU)
        | (C::Circ4, O::IQU)
        | (C::Circ4, O::IQUV)
        | (C::Linear2, O::I)
        | (C::Linear2, O::Q)
        | (C::Linear2, O::IQ)
        | (C::Circ2, O::I)
        | (C::Circ2, O::V)
        | (C::Circ2, O::IV)
        | (C::Single, O::I)
    )
}

/// Read a measurement-set visibility row into the padded 4-correlation
/// layout (mirrors Read_4Corr / Read_2Corr_Pad / Read_1Corr_Pad). The
/// getter indexes the raw correlation row.
#[inline]
pub fn read_padded(corr: CorrFormat, g: impl Fn(usize) -> Complex64) -> [Complex64; 4] {
    match corr {
        CorrFormat::Linear4 | CorrFormat::Circ4 => [g(0), g(1), g(2), g(3)],
        CorrFormat::Linear2 | CorrFormat::Circ2 => [g(0), zero(), zero(), g(1)],
        CorrFormat::Single => [g(0), zero(), zero(), g(0)],
    }
}

#[inline]
fn zero() -> Complex64 {
    Complex64::new(0.0, 0.0)
}

/// Stokes I/Q/U/V extraction per input format (Stokes.h macros).
fn components(corr: CorrFormat, v: &[Complex64; 4]) -> [Complex64; 4] {
    let half = Complex64::new(0.5, 0.0);
    let imhalf = Complex64::new(0.0, 0.5);
    match corr {
        CorrFormat::Linear4 => [
            (v[0] + v[3]) * half,               // I
            (v[0] - v[3]) * half,               // Q
            (v[1] + v[2]) * half,               // U
            (v[2] - v[1]) * imhalf,             // V = -(XY-YX)/2i
        ],
        CorrFormat::Circ4 => [
            (v[0] + v[3]) * half,               // I
            (v[1] + v[2]) * half,               // Q
            (v[2] - v[1]) * imhalf,             // U
            (v[0] - v[3]) * half,               // V
        ],
        CorrFormat::Linear2 => [
            (v[0] + v[3]) * half,               // I
            (v[0] - v[3]) * half,               // Q
            zero(),
            zero(),
        ],
        CorrFormat::Circ2 => [
            (v[0] + v[3]) * half,               // I
            zero(),
            zero(),
            (v[0] - v[3]) * half,               // V
        ],
        CorrFormat::Single => [v[0], zero(), zero(), zero()],
    }
}

/// Convert an accumulated 4-correlation visibility into the requested output
/// Stokes vector. `Ok(None)`-style unsupported pairs never reach here
/// (dispatch is validated up front); this returns an empty vector for
/// unsupported combinations defensively.
#[inline]
pub fn convert(corr: CorrFormat, out: OutStokes, vis: &[Complex64; 4]) -> Vec<Complex64> {
    let c = components(corr, vis);
    let (i, q, u, v) = (c[0], c[1], c[2], c[3]);
    match out {
        OutStokes::I => vec![i],
        OutStokes::Q => vec![q],
        OutStokes::U => vec![u],
        OutStokes::V => vec![v],
        OutStokes::IQ => vec![i, q],
        OutStokes::IU => vec![i, u],
        OutStokes::IV => vec![i, v],
        OutStokes::QU => vec![q, u],
        OutStokes::IQU => vec![i, q, u],
        OutStokes::IQUV => vec![i, q, u, v],
    }
}

// ---------------------------------------------------------------------------
// inverse operations: correlations from stokes (Stokes.h degridder policies).
// Each returns the padded 4-correlation visibility built from the degridded
// Stokes vector. `s` holds exactly OutStokes::n_pol() entries.
// ---------------------------------------------------------------------------

pub fn degrid_convert(out: OutStokes, corr: CorrFormat, s: &[Complex64]) -> [Complex64; 4] {
    use CorrFormat as Cf;
    use OutStokes as O;
    let (i, q, u, v): (Complex64, Complex64, Complex64, Complex64) = match out {
        O::I => (s[0], zero(), zero(), zero()),
        O::Q => (zero(), s[0], zero(), zero()),
        O::U => (zero(), zero(), s[0], zero()),
        O::V => (zero(), zero(), zero(), s[0]),
        O::IQ => (s[0], s[1], zero(), zero()),
        O::IU => (s[0], zero(), s[1], zero()),
        O::IV => (s[0], zero(), zero(), s[1]),
        O::QU => (zero(), s[0], s[1], zero()),
        O::IQU => (s[0], s[1], s[2], zero()),
        O::IQUV => (s[0], s[1], s[2], s[3]),
    };
    let iq = Complex64::new(0.0, 1.0);
    match (out, corr) {
        // single-Stokes predictions: I gridded onto the diagonal
        (O::I, _) => [i, zero(), zero(), i],
        // linear-feed predictions built from one or more Stokes
        (O::Q, Cf::Linear4) => [q, zero(), zero(), -q],
        (O::U, Cf::Linear4) => [zero(), u, u, zero()],
        (O::V, Cf::Linear4) => [zero(), v * iq, -v * iq, zero()],
        (O::IQ, Cf::Linear4) => [i + q, zero(), zero(), i - q],
        (O::IV, Cf::Linear4) => [i, v * iq, -v * iq, i],
        (O::IU, Cf::Linear4) => [i, u, u, i],
        (O::QU, Cf::Linear4) => [q, u, u, -q],
        (O::IQU, Cf::Linear4) => [i + q, u, u, i - q],
        (O::IQUV, Cf::Linear4) => [i + q, u + v * iq, u - v * iq, i - q],
        // circular-feed predictions
        (O::IQ, Cf::Circ4) => [i, q, q, i],
        (O::IU, Cf::Circ4) => [i, u * iq, -u * iq, i],
        (O::IV, Cf::Circ4) => [i + v, zero(), zero(), i - v],
        (O::IQU, Cf::Circ4) => [i, q + u * iq, q - u * iq, i],
        (O::IQUV, Cf::Circ4) => [i + v, q + u * iq, q - u * iq, i - v],
        // dual-correlation outputs
        (O::Q, Cf::Linear2) => [q, zero(), zero(), -q],
        (O::IQ, Cf::Linear2) => [i + q, zero(), zero(), i - q],
        (O::V, Cf::Circ2) => [v, zero(), zero(), -v],
        (O::IV, Cf::Circ2) => [i + v, zero(), zero(), i - v],
        _ => [zero(); 4],
    }
}

/// The degridder dispatch of pyDeGridderWPol: which (output Stokes, data
/// correlation format) pairs are supported, and with what shapes.
/// Returns (n_pol read from the grid, n_corr subtracted from the data).
pub fn degrid_supported(out: OutStokes, corr: CorrFormat) -> Option<(usize, usize)> {
    use CorrFormat as Cf;
    use OutStokes as O;
    match (out, corr) {
        (O::I, Cf::Linear4) => Some((1, 4)),
        (O::I, Cf::Linear2) => Some((1, 2)),
        (O::I, Cf::Circ4) => Some((1, 4)),
        (O::I, Cf::Circ2) => Some((1, 2)),
        (O::I, Cf::Single) => Some((1, 1)),
        (O::Q, Cf::Linear4) => Some((1, 4)),
        (O::Q, Cf::Linear2) => Some((1, 2)),
        (O::U, Cf::Linear4) => Some((1, 4)),
        (O::V, Cf::Linear4) => Some((1, 4)),
        (O::V, Cf::Circ2) => Some((1, 2)),
        (O::IQUV, Cf::Linear4) => Some((4, 4)),
        (O::IQUV, Cf::Circ4) => Some((4, 4)),
        (O::IQ, Cf::Linear4) => Some((2, 4)),
        (O::IQ, Cf::Circ4) => Some((2, 4)),
        (O::IQ, Cf::Linear2) => Some((2, 2)),
        (O::IU, Cf::Linear4) => Some((2, 4)),
        (O::IU, Cf::Circ4) => Some((2, 4)),
        (O::IV, Cf::Circ4) => Some((2, 4)),
        (O::IV, Cf::Linear4) => Some((2, 4)),
        (O::IV, Cf::Circ2) => Some((2, 2)),
        (O::QU, Cf::Linear4) => Some((2, 4)),
        (O::IQU, Cf::Linear4) => Some((3, 4)),
        (O::IQU, Cf::Circ4) => Some((3, 4)),
        _ => None,
    }
}

/// The correlation layout of a degrid call, from the two id arrays DDFacet's grid machine
/// passes with it: the MS correlation ids (`DataCorrelationFormat`: 9..12 for XX..YY, 5..8
/// for RR..LL, 1 for I) and the output Stokes ids (`ExpectedOutputStokes`, 1..4).
///
/// Returns (data correlation format, output Stokes, the `n_pol` read from the grid, and the
/// `n_corr` the `vis` buffer must have).  Every entry point resolves a call's layout through
/// this one function -- DDFacet's two, and killMS's, which resolves each of its facets once
/// when it builds the set -- so they all accept the same layouts and name a bad one the same
/// way.
pub fn degrid_layout(
    corr_ids: &[u16],
    pol_ids: &[u16],
) -> Result<(CorrFormat, OutStokes, usize, usize), String> {
    validate_corr_ids(corr_ids)?;
    let names: Vec<&str> = corr_ids
        .iter()
        .map(|&i| STOKES_LOOKUP[i as usize])
        .collect();
    let corr_format = format_from_names_pub(&names)?;
    let out_stokes = out_stokes_from_ids(pol_ids)?;
    match degrid_supported(out_stokes, corr_format) {
        Some((n_pol, n_corr)) => Ok((corr_format, out_stokes, n_pol, n_corr)),
        None => Err("Cannot convert input Stokes parameter to desired output correlations.".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex;

    /// The one resolver of a degrid call's correlation layout (`degrid_layout`): the shapes
    /// it advertises are the dispatch table's, and a layout the kernel has no path for is an
    /// error that says so rather than a guess.
    #[test]
    fn degrid_layout_is_the_dispatch_table_from_ids() {
        assert_eq!(degrid_layout(&[9, 10, 11, 12], &[1]), Ok((CorrFormat::Linear4, OutStokes::I, 1, 4)));
        assert_eq!(degrid_layout(&[9, 12], &[1]), Ok((CorrFormat::Linear2, OutStokes::I, 1, 2)));
        assert_eq!(degrid_layout(&[5, 8], &[1, 4]), Ok((CorrFormat::Circ2, OutStokes::IV, 2, 2)));
        assert_eq!(degrid_layout(&[5, 6, 7, 8], &[1, 2, 3, 4]), Ok((CorrFormat::Circ4, OutStokes::IQUV, 4, 4)));
        assert_eq!(degrid_layout(&[1], &[1]), Ok((CorrFormat::Single, OutStokes::I, 1, 1)));
        // the table's gaps
        let e = degrid_layout(&[5, 8], &[1, 2]).unwrap_err();
        assert!(e.contains("Cannot convert input Stokes parameter"), "unhelpful error: {}", e);
        // an id that is not a correlation, and an output that is not a Stokes parameter
        assert!(degrid_layout(&[9, 10, 11, 13], &[1]).unwrap_err().contains("correlation input type"));
        assert!(degrid_layout(&[9, 10, 11, 12], &[5]).unwrap_err().contains("polarization output type"));
        // [XX, I]: each id is legal, the pair is not a format the kernel reads
        assert!(degrid_layout(&[9, 1], &[1]).is_err());
    }

    fn c(re: f64, im: f64) -> Complex64 {
        Complex::new(re, im)
    }

    /// Regression for the Phase-1 IU bug: gridding {"I","U"} from linear
    /// feeds must produce U=(XY+YX)/2, not Q=(XX-YY)/2.
    #[test]
    fn iu_from_linear_feeds() {
        let vis = [c(1., 0.), c(0.3, 0.1), c(0.3, -0.1), c(1., 0.)];
        let out = convert(CorrFormat::Linear4, OutStokes::IU, &vis);
        assert_eq!(out[0], c(1., 0.));
        assert_eq!(out[1], c(0.3, 0.));
    }

    /// The old C++ miswire gridded Q here; this pins the rejection of the
    /// value that bug produced.
    #[test]
    fn iu_is_not_q() {
        let vis = [c(1., 0.), c(0.3, 0.1), c(0.3, -0.1), c(1., 0.)];
        let out = convert(CorrFormat::Linear4, OutStokes::IU, &vis);
        assert_ne!(out[1], c(0., 0.)); // Q would be (XX-YY)/2 = 0
    }

    #[test]
    fn iquv_conversions() {
        // V of circular feeds: (RR-LL)/2
        let vis = [c(1., 0.), c(0., 0.), c(0., 0.), c(0.4, 0.)];
        let out = convert(CorrFormat::Circ4, OutStokes::IQUV, &vis);
        assert_eq!(out[0], c(0.7, 0.));
        assert_eq!(out[3], c(0.3, 0.));

        // V of linear feeds: -i(XY-YX)/2 = -i(0.2i)/2 = 0.1
        let vis = [c(1., 0.), c(0.3, 0.1), c(0.3, -0.1), c(1., 0.)];
        let out = convert(CorrFormat::Linear4, OutStokes::IQUV, &vis);
        assert_eq!(out[3], c(0.1, 0.));
    }

    #[test]
    fn single_and_dual_padding() {
        let out = convert(CorrFormat::Single, OutStokes::I, &[c(0.8, 0.); 4]);
        assert_eq!(out[0], c(0.8, 0.));

        // XX YY (padded to [XX,0,0,YY]) -> I=(XX+YY)/2
        let out = convert(
            CorrFormat::Linear2,
            OutStokes::IQ,
            &[c(1., 0.), c(0., 0.), c(0., 0.), c(0.4, 0.)],
        );
        assert_eq!(out[0], c(0.7, 0.));
        assert_eq!(out[1], c(0.3, 0.));

        // RR LL -> IV: V=(RR-LL)/2
        let out = convert(
            CorrFormat::Circ2,
            OutStokes::IV,
            &[c(1., 0.), c(0., 0.), c(0., 0.), c(0.4, 0.)],
        );
        assert_eq!(out[1], c(0.3, 0.));

        // padding reads: 2corr input lands on slots 0 and 3, single corr
        // is copied to both diagonal slots
        let p2 = read_padded(CorrFormat::Linear2, |k| c(k as f64, 0.));
        assert_eq!(p2, [c(0., 0.), c(0., 0.), c(0., 0.), c(1., 0.)]);
        let p1 = read_padded(CorrFormat::Single, |k| c(k as f64, 0.));
        assert_eq!(p1, [c(0., 0.), c(0., 0.), c(0., 0.), c(0., 0.)]);
    }

    #[test]
    fn dispatch_table_mirrors_cpp() {
        assert!(supported(CorrFormat::Linear4, OutStokes::QU));
        assert!(supported(CorrFormat::Circ4, OutStokes::IQU));
        assert!(!supported(CorrFormat::Linear2, OutStokes::IV));
        assert!(!supported(CorrFormat::Circ2, OutStokes::IQ));
        assert!(!supported(CorrFormat::Single, OutStokes::IQ));
        // DDFacet#45: Q from XX/YY and V from RR/LL are formable (0.5(c0-c1))
        // and must dispatch, on both the grid and degrid sides
        assert!(supported(CorrFormat::Linear2, OutStokes::Q));
        assert!(supported(CorrFormat::Circ2, OutStokes::V));
        assert!(degrid_supported(OutStokes::Q, CorrFormat::Linear2).is_some());
        assert!(degrid_supported(OutStokes::V, CorrFormat::Circ2).is_some());
        // ... while U (linear 2-corr) and Q (circular 2-corr) are zero by
        // construction and stay rejected
        assert!(!supported(CorrFormat::Linear2, OutStokes::U));
        assert!(!supported(CorrFormat::Circ2, OutStokes::Q));
    }

    /// DDFacet#45: the residue dump of a 2-correlation MS must reach the
    /// backend's Q conversion, which components() has always implemented
    /// ((XX-YY)/2); only the dispatch tables were missing the pair.
    #[test]
    fn q_from_linear2() {
        let vis = [c(1., 0.), c(0., 0.), c(0., 0.), c(0.4, 0.)];
        let out = convert(CorrFormat::Linear2, OutStokes::Q, &vis);
        assert_eq!(out[0], c(0.3, 0.));
        // and the degrid side must round-trip it onto the diagonal hands
        let vis4 = degrid_convert(OutStokes::Q, CorrFormat::Linear2, &out);
        assert_eq!(vis4, [c(0.3, 0.), c(0., 0.), c(0., 0.), c(-0.3, 0.)]);
        assert_eq!(
            degrid_supported(OutStokes::Q, CorrFormat::Linear2),
            Some((1, 2))
        );
    }


    #[test]
    fn id_validation() {
        assert!(corr_format_from_ids(&[9, 10, 11, 12]).is_ok());
        assert!(corr_format_from_ids(&[1]).is_ok());
        assert!(corr_format_from_ids(&[0]).is_err());
        assert!(corr_format_from_ids(&[13]).is_err());
        assert!(out_stokes_from_ids(&[1, 3]).is_ok());
        assert!(out_stokes_from_ids(&[5]).is_err());
        // [XX, I]: each id is individually legal, but the combination is not
        // a supported input format -> "cannot convert" at dispatch time
        assert!(validate_corr_ids(&[9, 1]).is_ok());
        assert!(corr_format_from_ids(&[9, 1]).is_err());
    }

    /// For every (out, corr) pair the degrid table advertises, degrid->convert
    /// must be the identity (up to f64 rounding), and the advertised table must
    /// agree with the implementation: a pair the table refuses must hit the
    /// `_ => zeros` arm of `degrid_convert`, never a silently-partial result.
    #[test]
    fn degrid_table_round_trips_and_matches_the_implementation() {
        use CorrFormat as Cf;
        use OutStokes as O;
        let outs = [O::I, O::Q, O::U, O::V, O::IQ, O::IU, O::IV, O::QU, O::IQU, O::IQUV];
        let corrs = [Cf::Linear4, Cf::Circ4, Cf::Linear2, Cf::Circ2, Cf::Single];
        for out in outs {
            for corr in corrs {
                let s: Vec<Complex64> = (0..out.n_pol())
                    .map(|k| c(0.5 + k as f64, -0.25 - k as f64))
                    .collect();
                let vis4 = degrid_convert(out, corr, &s);
                let implemented = vis4.iter().any(|v| v.norm() != 0.0);
                let advertised = degrid_supported(out, corr);
                assert_eq!(
                    advertised.is_some(),
                    implemented,
                    "({:?}, {:?}): the degrid table says {}, the implementation says {}",
                    out, corr, advertised.is_some(), implemented
                );
                if let Some((n_pol, _n_corr)) = advertised {
                    assert_eq!(n_pol, out.n_pol(), "({:?}, {:?}) advertises the wrong n_pol",
                               out, corr);
                    let back = convert(corr, out, &vis4);
                    for k in 0..out.n_pol() {
                        assert!(
                            (back[k] - s[k]).norm() < 1e-12,
                            "({:?}, {:?}) slot {}: degrid -> convert gave {} instead of {}",
                            out, corr, k, back[k], s[k]
                        );
                    }
                }
            }
        }
    }

    /// The degrid n_corr must match what the degridder actually subtracts: 4 for
    /// the full-feed formats, 2 for the dual ones, 1 for I/Single.
    #[test]
    fn degrid_table_reports_the_correlations_it_subtracts() {
        use CorrFormat as Cf;
        use OutStokes as O;
        assert_eq!(degrid_supported(O::I, Cf::Single), Some((1, 1)));
        assert_eq!(degrid_supported(O::I, Cf::Linear2), Some((1, 2)));
        assert_eq!(degrid_supported(O::I, Cf::Linear4), Some((1, 4)));
        assert_eq!(degrid_supported(O::IQUV, Cf::Linear4), Some((4, 4)));
        assert_eq!(degrid_supported(O::IV, Cf::Circ2), Some((2, 2)));
        assert_eq!(degrid_supported(O::QU, Cf::Linear4), Some((2, 4)));
        assert_eq!(degrid_supported(O::IQU, Cf::Circ4), Some((3, 4)));
        // pairs the C++ degridder does not implement
        assert_eq!(degrid_supported(O::V, Cf::Circ4), None);
        assert_eq!(degrid_supported(O::V, Cf::Linear2), None);
        assert_eq!(degrid_supported(O::IQ, Cf::Single), None);
        assert_eq!(degrid_supported(O::IQUV, Cf::Linear2), None);
    }

}
