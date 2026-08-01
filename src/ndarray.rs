use std::f64::EPSILON;

use arpack_ng_sys::*;
use log::warn;
use ndarray::prelude::*;
use num_complex::Complex64;

use crate::{Arpack, Error, Which, MUTEX, ZERO};

// TODO, maybe generalize this and add a method for when only the eigenvalues are needed
impl Arpack for Array2<Complex64> {
    type Result = Array1<Complex64>;
    type ResultVec = (Array1<Complex64>, Array2<Complex64>);

    fn eigenvalues(
        &self,
        which: &Which,
        nev: usize,
        ncv: usize,
        maxiter: usize,
        tolerance: Option<f64>,
    ) -> Result<Self::Result, Error> {
        if !self.is_square() {
            return Err(Error::NonSquare);
        }
        let n = self.dim().0;
        let (val, _) = arpack_c64(
            |v1, mut v2| v2.assign(&self.dot(&v1)),
            n,
            which.as_str(),
            nev,
            ncv,
            maxiter,
            false,
            tolerance,
        )?;
        Ok(val)
    }

    fn eigenvectors(
        &self,
        which: &Which,
        nev: usize,
        ncv: usize,
        maxiter: usize,
        tolerance: Option<f64>,
    ) -> Result<Self::ResultVec, Error> {
        if !self.is_square() {
            return Err(Error::NonSquare);
        }
        let n = self.dim().0;
        let (val, vec_optional) = arpack_c64(
            |v1, mut v2| v2.assign(&self.dot(&v1)),
            n,
            which.as_str(),
            nev,
            ncv,
            maxiter,
            true,
            tolerance,
        )
        .expect("Error during arpack");
        Ok((val, vec_optional.unwrap()))
    }
}

pub fn eigenvalues<F>(
    av: F,
    n: usize,
    which: &Which,
    nev: usize,
    ncv: usize,
    maxiter: usize,
    tolerance: Option<f64>,
) -> Result<Array1<Complex64>, Error>
where
    F: FnMut(ArrayView1<Complex64>, ArrayViewMut1<Complex64>),
{
    let (res, _) = arpack_c64(av, n, which.as_str(), nev, ncv, maxiter, false, tolerance)?;
    Ok(res)
}

pub fn eigenvectors<F>(
    av: F,
    n: usize,
    which: &Which,
    nev: usize,
    ncv: usize,
    maxiter: usize,
    tolerance: Option<f64>,
) -> Result<(Array1<Complex64>, Array2<Complex64>), Error>
where
    F: FnMut(ArrayView1<Complex64>, ArrayViewMut1<Complex64>),
{
    let (val, vec_optional) =
        arpack_c64(av, n, which.as_str(), nev, ncv, maxiter, true, tolerance)?;
    Ok((
        val,
        vec_optional.expect("eigenvectors were requested from arpack_c64"),
    ))
}

fn arpack_c64<F>(
    mut av: F,
    n: usize,
    which: &str,
    nev: usize,
    ncv: usize,
    maxiter: usize,
    vectors: bool,
    tolerance: Option<f64>,
) -> Result<(Array1<Complex64>, Option<Array2<Complex64>>), Error>
where
    F: FnMut(ArrayView1<Complex64>, ArrayViewMut1<Complex64>),
{
    let tol = tolerance.unwrap_or(EPSILON);
    let g = MUTEX.lock().unwrap();
    let mut ido = 0;
    let mut resid: Array1<Complex64> = Array1::zeros(n);
    let mut v: Array2<Complex64> = Array2::zeros((n, ncv));
    let mut iparam = [0; 11];
    iparam[0] = 1;
    iparam[2] = maxiter as i32;
    iparam[6] = 1;
    let mut ipntr = [0; 14];
    let mut workd = Array1::zeros(3 * n);
    let lworkl = 3 * ncv.pow(2) + 6 * ncv;
    let mut workl: Array1<Complex64> = Array1::zeros(lworkl);
    let mut rwork = vec![0.; ncv];
    let mut info = 0;
    while ido != 99 {
        unsafe {
            znaupd_c(
                &mut ido,
                "I".as_ptr() as *const i8,
                n as i32,
                which.as_ptr() as *const i8,
                nev as i32,
                tol,
                resid.as_mut_ptr() as *mut __BindgenComplex<f64>,
                ncv as i32,
                v.as_mut_ptr() as *mut __BindgenComplex<f64>,
                n as i32,
                iparam.as_mut_ptr(),
                ipntr.as_mut_ptr(),
                workd.as_mut_ptr() as *mut __BindgenComplex<f64>,
                workl.as_mut_ptr() as *mut __BindgenComplex<f64>,
                lworkl as i32,
                rwork.as_mut_ptr(),
                &mut info,
            );
        }
        if (ido == -1) || (ido == 1) {
            let v = workd
                .slice(s![ipntr[0] as usize - 1..ipntr[0] as usize + n - 1])
                .to_owned();
            av(
                v.view(),
                workd.slice_mut(s![ipntr[1] as usize - 1..ipntr[1] as usize + n - 1]),
            );
        }
    }
    match info {
        0 | 2 => {}
        1 => {
            warn!(
                "ARPACK reached the maximum number of iterations (maxiter={}). Not all requested eigenvalues may have converged to the specified tolerance.",
                maxiter
            );
        }
        -1 => return Err(Error::IllegalParameters("N must be positive.".to_string())),
        -2 => {
            return Err(Error::IllegalParameters(
                "NEV must be positive.".to_string(),
            ))
        }
        -3 => {
            return Err(Error::IllegalParameters(
                "NCV-NEV >= 2 and less than or equal to N.".to_string(),
            ))
        }
        -4 => {
            return Err(Error::IllegalParameters(
                "Maximum iterations must be greater than 0.".to_string(),
            ))
        }
        -5 => {
            return Err(Error::IllegalParameters(
                "Maximum iterations must be greater than 0.".to_string(),
            ))
        }
        i => return Err(Error::Other(i)),
    }

    // IPARAM(5) holds the number of converged Ritz values.
    let converged = iparam[4].max(0) as usize;
    if converged < nev {
        return Err(Error::NotConverged {
            converged,
            requested: nev,
            max_iter_reached: info == 1,
        });
    }

    let select = vec![false as i32; ncv];
    let mut d: Array1<Complex64> = Array1::zeros(nev + 1);
    let mut z: Array2<Complex64> = Array2::zeros((n, nev));
    let mut workev: Array1<Complex64> = Array1::zeros(2 * ncv);
    unsafe {
        zneupd_c(
            vectors as i32,
            "A".as_ptr() as *const i8,
            select.as_ptr(),
            d.as_mut_ptr() as *mut __BindgenComplex<f64>,
            z.as_mut_ptr() as *mut __BindgenComplex<f64>,
            n as i32,
            ZERO,
            workev.as_mut_ptr() as *mut __BindgenComplex<f64>,
            "I".as_ptr() as *const i8,
            n as i32,
            "LR".as_ptr() as *const i8,
            nev as i32,
            tol,
            resid.as_mut_ptr() as *mut __BindgenComplex<f64>,
            ncv as i32,
            v.as_mut_ptr() as *mut __BindgenComplex<f64>,
            n as i32,
            iparam.as_mut_ptr(),
            ipntr.as_mut_ptr(),
            workd.as_mut_ptr() as *mut __BindgenComplex<f64>,
            workl.as_mut_ptr() as *mut __BindgenComplex<f64>,
            lworkl as i32,
            rwork.as_mut_ptr(),
            &mut info,
        );
    }
    drop(g);

    match info {
        0 => {}
        1 => {
            warn!(
                "ZNEUPD INFO=1: 'The Schur form computed by LAPACK routine csheqr could not be reordered by LAPACK routine ztrsen'",
            );
        }
        -1 => {
            return Err(Error::IllegalParameters(
                "N must be positive (ZNEUPD -1).".to_string(),
            ))
        }
        -2 => {
            return Err(Error::IllegalParameters(
                "NEV must be positive (ZNEUPD -2).".to_string(),
            ))
        }
        -3 => {
            return Err(Error::IllegalParameters(
                "NCV-NEV >= 1 and <= N (ZNEUPD -3).".to_string(),
            ))
        }
        -5 => {
            return Err(Error::IllegalParameters(
                "WHICH must be one of 'LM', 'SM', 'LR', 'SR', 'LI', 'SI' (ZNEUPD -5).".to_string(),
            ))
        }
        -6 => {
            return Err(Error::IllegalParameters(
                "BMAT must be 'I' or 'G' (ZNEUPD -6).".to_string(),
            ))
        }
        -7 => {
            return Err(Error::IllegalParameters(
                "WORKL array is not sufficient (ZNEUPD -7).".to_string(),
            ))
        }
        -10 => {
            return Err(Error::IllegalParameters(
                "IPARAM(7) must be 1, 2, or 3 (ZNEUPD -10).".to_string(),
            ))
        }
        -11 => {
            return Err(Error::IllegalParameters(
                "IPARAM(7)=1 and BMAT='G' are incompatible (ZNEUPD -11).".to_string(),
            ))
        }
        -12 => {
            return Err(Error::IllegalParameters(
                "HOWMANY='S' not yet implemented (ZNEUPD -12).".to_string(),
            ))
        }
        -13 => {
            return Err(Error::IllegalParameters(
                "HOWMANY must be 'A' or 'P' if RVEC=true (ZNEUPD -13).".to_string(),
            ))
        }
        -14 => return Err(Error::Other(-14)),
        -15 => return Err(Error::Other(-15)),

        -8 => return Err(Error::Other(-8)),
        -9 => return Err(Error::Other(-9)),
        i => return Err(Error::Other(i)),
    }

    let eigenvectors = if vectors { Some(z) } else { None };

    Ok((d.slice(s![0..nev]).to_owned(), eigenvectors))
}
