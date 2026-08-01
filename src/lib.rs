use arpack_ng_sys::*;
use lazy_static::lazy_static;
use std::{fmt, sync::Mutex};

#[cfg(feature = "ndarray")]
pub mod ndarray;

#[cfg(feature = "nalgebra")]
pub mod nalgebra;

lazy_static! {
    static ref MUTEX: Mutex<()> = Mutex::new(());
}

#[derive(Debug)]
pub enum Error {
    NonSquare,
    IllegalParameters(String),
    NotConverged {
        converged: usize,
        requested: usize,
        max_iter_reached: bool,
    },
    Other(i32),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Error::NonSquare => f.write_str("Non square matrix."),
            Error::IllegalParameters(s) => write!(f, "Invalid parameters: {}", s),
            Error::NotConverged {
                converged,
                requested,
                max_iter_reached,
            } => write!(
                f,
                "ARPACK converged only {} of the {} requested eigenvalues{}. \
                 Increase ncv or maxiter, or request fewer eigenvalues.",
                converged,
                requested,
                if *max_iter_reached {
                    " (maximum number of iterations reached)"
                } else {
                    ""
                }
            ),
            Error::Other(i) => write!(f, "Arpack error (code {})", i),
        }
    }
}

#[derive(Debug, Clone)]
pub enum Which {
    LargestMagnitude,
    SmallestMagnitude,
    LargestRealPart,
    SmallestRealPart,
    LargestImaginaryPart,
    SmallestImaginaryPart,
}

impl Which {
    fn as_str(&self) -> &'static str {
        match self {
            Which::LargestMagnitude => "LM",
            Which::SmallestMagnitude => "SM",
            Which::LargestRealPart => "LR",
            Which::SmallestRealPart => "SR",
            Which::LargestImaginaryPart => "LI",
            Which::SmallestImaginaryPart => "SI",
        }
    }
}

impl std::error::Error for Error {}

pub trait Arpack {
    type Result;
    type ResultVec;

    fn eigenvalues(
        &self,
        which: &Which,
        nev: usize,
        ncv: usize,
        maxiter: usize,
        tol: Option<f64>,
    ) -> Result<Self::Result, Error>;
    fn eigenvectors(
        &self,
        which: &Which,
        nev: usize,
        ncv: usize,
        maxiter: usize,
        tol: Option<f64>,
    ) -> Result<Self::ResultVec, Error>;
}

const ZERO: __BindgenComplex<f64> = __BindgenComplex { re: 0., im: 0. };
