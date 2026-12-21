use crate::utils::AnnDataLike;
use snapatac2_core::utils::{csr_from_rows, CsrMatrix, PrefetchIterator};

use anndata::{
    data::{ArrayConvert, SelectInfoElem, Stackable},
    AnnDataOp, ArrayData, ArrayElemOp, Backend, Selectable,
};
use anndata_hdf5::H5;
use anyhow::Context as _;
use anyhow::{ensure, Result};
use indicatif::{ProgressIterator, ProgressStyle};
use itertools::Itertools;
use log::info;
use ndarray::{Array1, Array2, Axis};
use numpy::{array::PyArrayMethods, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyanndata::data::PyArrayData;
use pyo3::{ffi::c_str, prelude::*};
use rand::SeedableRng;
use rayon::{iter::IntoParallelIterator, prelude::ParallelIterator};
use std::{collections::HashSet, ops::Deref};

#[pyfunction]
#[pyo3(signature = (anndata, selected_features, n_components, random_state, feature_weights=None))]
pub(crate) fn spectral_embedding<'py>(
    py: Python<'py>,
    anndata: AnnDataLike,
    selected_features: &Bound<'_, PyAny>,
    n_components: usize,
    random_state: i64,
    feature_weights: Option<Vec<f64>>,
) -> Result<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>)> {
    macro_rules! run {
        ($data:expr) => {{
            let slice = pyanndata::data::to_select_elem(selected_features, $data.n_vars()?)?;
            let mut mat: CsrMatrix<f64> = $data
                .x()?
                .slice_axis_cast(1, slice)?
                .context("X is empty")?;
            ensure!(mat.is_csr(), "X must be a CSR matrix");
            if let Some(weights) = feature_weights {
                normalize(&mut mat, &weights);
            } else {
                let weights = idf(&mat);
                normalize(&mut mat, &weights);
            }

            let (v, u, _) = spectral_mf(mat, n_components, random_state)?;
            anyhow::Ok((v, u))
        }};
    }
    let (evals, evecs) = crate::with_anndata!(&anndata, run)?;

    Ok((
        PyArray1::from_owned_array(py, evals),
        PyArray2::from_owned_array(py, evecs),
    ))
}

/// Matrix-free spectral embedding.
/// The input is assumed to be a csr matrix with rows normalized to unit L2 norm.
fn spectral_mf(
    mut input: CsrMatrix<f64>,
    n_components: usize,
    random_state: i64,
) -> Result<(Array1<f64>, Array2<f64>, Array1<f64>)> {
    let mut col_sum = Array1::zeros(input.cols());
    input
        .indices()
        .iter()
        .zip(input.data())
        .for_each(|(i, x)| col_sum[*i as usize] += x);
    let mut degree_inv: Array1<f64> = &input * &col_sum;
    degree_inv.mapv_inplace(|x| (x - 1.0).recip());

    // row-wise normalization using degrees.
    input
        .outer_iterator_mut()
        .zip(degree_inv.iter())
        .for_each(|(mut row, d)| row.map_inplace(|x| x * d.sqrt()));

    // Compute eigenvalues and eigenvectors
    let (v, u) = Python::attach(|py| {
        let fun: Py<PyAny> = PyModule::from_code(
            py,
            c_str!(
                "def eigen(X, D, k, seed):
                from scipy.sparse.linalg import LinearOperator, eigsh
                import numpy
                numpy.random.seed(seed)
                def f(v):
                    return X @ (v.T @ X).T - D * v

                n = X.shape[0]
                A = LinearOperator((n, n), matvec=f, dtype=numpy.float64)
                evals, evecs = eigsh(A, k=k, v0=numpy.random.rand(n))
                ix = evals.argsort()[::-1]
                evals = evals[ix]
                evecs = evecs[:, ix]
                return (evals, evecs)"
            ),
            c_str!(""),
            c_str!(""),
        )?
        .getattr("eigen")?
        .into();
        let args = (
            PyArrayData::from(ArrayData::from(input)),
            PyArray1::from_slice(py, degree_inv.as_slice().unwrap()),
            n_components,
            random_state,
        );
        let result = fun.call1(py, args)?;
        let (evals, evecs): (PyReadonlyArray1<'_, f64>, PyReadonlyArray2<'_, f64>) =
            result.extract(py)?;

        anyhow::Ok((evals.to_owned_array(), evecs.to_owned_array()))
    })?;
    degree_inv.mapv_inplace(f64::recip);
    Ok((v, u, degree_inv))
}

#[pyfunction]
pub(crate) fn spectral_embedding_nystrom<'py>(
    py: Python<'py>,
    anndata: AnnDataLike,
    selected_features: &Bound<'_, PyAny>,
    n_components: usize,
    sample_size: usize,
    weighted_by_degree: bool,
    chunk_size: usize,
    feature_weights: Option<Vec<f64>>,
    num_threads: usize,
) -> Result<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>)> {
    macro_rules! run {
        ($data:expr) => {{
            // Get feature indices
            let selected_features =
                pyanndata::data::to_select_elem(selected_features, $data.n_vars()?)?;

            // Get sample indices
            let n_obs = $data.n_obs()?;
            let mut rng = rand::rngs::StdRng::seed_from_u64(2023);
            let idx = if weighted_by_degree {
                todo!()
                /*
                let weights = compute_probs(&compute_degrees($data, &selected_features, &weights));
                rand::seq::index::sample_weighted(&mut rng, n_obs, |i| weights[i], sample_size)?
                    .into_vec()
                */
            } else {
                rand::seq::index::sample(&mut rng, n_obs, sample_size).into_vec()
            };
            let selected_samples: HashSet<usize> = idx.into_iter().collect();

            let style = ProgressStyle::with_template(
                "[{elapsed}] {bar:40.cyan/blue} {pos:>7}/{len:7} (eta: {eta})",
            )
            .unwrap();
            info!("Compute IDF and extract submatrix...");
            // Extract submatrix and compute idf
            let feat = selected_features.clone();
            // TODO: use `chunks_cast::<CsrMatrix<f64>>` in both chunk loops below once
            // https://github.com/scverse/anndata-rs/pull/93 is released
            // (makes its iterator `'static`, which `PrefetchIterator` needs)
            let (seed_mat, idf): (CsrMatrix<f64>, Vec<f64>) = get_submatrix_and_idf(
                PrefetchIterator::new(
                    $data
                        .x()?
                        .chunks::<ArrayData>(chunk_size * num_threads)?
                        .context("X is empty")?
                        .map(move |chunk| {
                            let (x, i, j) = chunk?;
                            let mat: CsrMatrix<f64> = x.try_convert()?;
                            ensure!(mat.is_csr(), "X must be a CSR matrix");
                            anyhow::Ok((mat.select_axis(1, &feat)?, i, j))
                        })
                        .progress_with_style(style.clone())
                        .with_finish(indicatif::ProgressFinish::Abandon),
                    1,
                ),
                selected_samples,
            )?;
            let weights = if let Some(weights) = feature_weights {
                weights
            } else {
                idf
            };

            let nystrom = Nystrom::new(seed_mat, n_components, weights)?;
            info!("Apply Nystrom to out-of-sample data...");
            let data_iter = PrefetchIterator::new(
                $data
                    .x()?
                    .chunks::<ArrayData>(chunk_size * num_threads)?
                    .context("X is empty")?
                    .map(move |r| {
                        let mat: CsrMatrix<f64> = r?.0.try_convert()?;
                        ensure!(mat.is_csr(), "X must be a CSR matrix");
                        mat.select_axis(1, &selected_features)
                    })
                    .progress_with_style(style)
                    .with_finish(indicatif::ProgressFinish::Abandon),
                1,
            );
            let results: Vec<f64> = data_iter
                .map_ok(|mat| {
                    nystrom
                        .par_transform(mat, n_obs, num_threads)
                        .into_iter()
                        .flatten()
                })
                .flatten_ok()
                .try_collect()?;

            anyhow::Ok((
                nystrom.evals,
                Array2::from_shape_vec((n_obs, n_components), results).unwrap(),
            ))
        }};
    }

    let (evals, evecs) = crate::with_anndata!(&anndata, run)?;
    Ok((
        PyArray1::from_owned_array(py, evals),
        PyArray2::from_owned_array(py, evecs),
    ))
}

struct Nystrom {
    evals: Array1<f64>,
    qmat: Array2<f64>,
    feature_weights: Vec<f64>,
}

impl Nystrom {
    fn new(
        mut seed_mat: CsrMatrix<f64>,
        n_components: usize,
        feature_weights: Vec<f64>,
    ) -> Result<Self> {
        // feature weighting and L2 norm normalization.
        normalize(&mut seed_mat, &feature_weights);

        info!("Compute embeddings for {} landmarks...", seed_mat.rows());
        let (evals, mut evecs, degrees) = spectral_mf(seed_mat.clone(), n_components, 0)?;

        // normalize the eigenvectors by degrees.
        evecs
            .axis_iter_mut(Axis(0))
            .zip(degrees.iter())
            .for_each(|(mut row, d)| row *= d.sqrt().recip());

        // normalize the eigenvectors by eigenvalues.
        evecs
            .axis_iter_mut(Axis(1))
            .zip(evals.iter())
            .for_each(|(mut col, v)| col *= v.recip());

        let qmat = &seed_mat.transpose_view() * &evecs;

        Ok(Self {
            evals,
            qmat,
            feature_weights,
        })
    }

    fn par_transform(
        &self,
        mut mat: CsrMatrix<f64>,
        scale_factor: usize,
        num_threads: usize,
    ) -> Vec<Array2<f64>> {
        let scale_factor = scale_factor as f64 / mat.rows() as f64;
        // feature weighting and L2 norm normalization.
        normalize(&mut mat, &self.feature_weights);
        let nrows = mat.rows();
        let chunk_size = (nrows + num_threads - 1) / num_threads;
        (0..num_threads)
            .into_par_iter()
            .map(|i| {
                let start = (i * chunk_size).min(nrows);
                let end = ((i + 1) * chunk_size).min(nrows);
                self.scale(&mat.slice_outer(start..end) * &self.qmat, scale_factor)
            })
            .collect()
    }

    fn transform(&self, mut mat: CsrMatrix<f64>, scale_factor: usize) -> Array2<f64> {
        let scale_factor = scale_factor as f64 / mat.rows() as f64;
        // feature weighting and L2 norm normalization.
        normalize(&mut mat, &self.feature_weights);
        self.scale(&mat * &self.qmat, scale_factor)
    }

    fn scale(&self, mut qmat: Array2<f64>, scale_factor: f64) -> Array2<f64> {
        let q_sum = qmat.sum_axis(Axis(0)) * &self.evals * scale_factor;
        let mut d = qmat.dot(&q_sum);

        // make sure d > 0
        let mut d_min = f64::MAX;
        d.iter().for_each(|x| {
            if *x > 0.0 && *x < d_min {
                d_min = *x
            }
        });
        d_min = d_min.sqrt();
        d.iter_mut().for_each(|x| {
            if *x <= 0.0 {
                *x = d_min
            } else {
                *x = x.sqrt();
            }
        });

        qmat.axis_iter_mut(Axis(0))
            .zip(&d)
            .for_each(|(mut row, d)| row /= *d);
        qmat
    }
}

fn idf(input: &CsrMatrix<f64>) -> Vec<f64> {
    let mut idf = vec![0.0; input.cols()];
    input.indices().iter().for_each(|i| idf[*i as usize] += 1.0);
    let n = input.rows() as f64;
    if idf.iter().all_equal() {
        vec![1.0; idf.len()]
    } else {
        idf.iter_mut().for_each(|x| {
            if *x == 0.0 {
                *x = 1.0;
            } else if *x == n {
                *x = n - 1.0;
            }
            *x = (n / *x).ln()
        });
        idf
    }
}

/// Extract submatrix given row and column indices from an iterator of matrices.
/// Also compute idf from the matrices.
fn get_submatrix_and_idf<I>(
    mat_iter: I,
    row_indices: HashSet<usize>,
) -> Result<(CsrMatrix<f64>, Vec<f64>)>
where
    I: IntoIterator<Item = Result<(CsrMatrix<f64>, usize, usize)>>,
{
    let mut idf: Option<Vec<f64>> = None;
    let mut n = 0.0;
    let mut update_idf = |mat: &CsrMatrix<f64>| {
        let ncols = mat.cols();
        if idf.is_none() {
            idf = Some(vec![0.0; ncols]);
        }

        n += mat.rows() as f64;
        mat.indices()
            .iter()
            .for_each(|i| idf.as_mut().unwrap()[*i as usize] += 1.0);
    };

    let mat = {
        let results = mat_iter.into_iter().map(|r| {
            let (m, i, j) = r?;
            update_idf(&m);
            let row_idx = (i..j)
                .filter(|x| row_indices.contains(x))
                .map(|x| x - i)
                .collect::<Vec<_>>();
            m.select_axis(0, SelectInfoElem::from(row_idx))
        });
        itertools::process_results(results, |iter| Stackable::vstack(iter))??
    };

    let idf = idf.unwrap_or_default();
    let idf = if idf.iter().all_equal() {
        vec![1.0; idf.len()]
    } else {
        idf.into_iter()
            .map(|mut x| {
                if x == 0.0 {
                    x = 1.0;
                } else if x == n {
                    x = n - 1.0;
                }
                (n / x).ln()
            })
            .collect()
    };
    Ok((mat, idf))
}

/// feature weighting and L2 norm normalization.
fn normalize(input: &mut CsrMatrix<f64>, feature_weights: &[f64]) {
    // sprs’ mutable row iterator isn’t `Send`, so compute the norms in parallel first
    let norms: Vec<f64> = (0..input.rows())
        .into_par_iter()
        .map(|i| {
            let row = input.outer_view(i).unwrap();
            row.iter()
                .map(|(j, x)| (x * feature_weights[j]).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    input
        .outer_iterator_mut()
        .zip(norms)
        .for_each(|(mut row, norm)| {
            row.iter_mut()
                .for_each(|(j, x)| *x = *x * feature_weights[j] / norm);
        });
}

fn hstack(m1: CsrMatrix<f64>, m2: CsrMatrix<f64>) -> CsrMatrix<f64> {
    let c1 = m1.cols();
    let vec = m1
        .outer_iterator()
        .zip(m2.outer_iterator())
        .map(|(r1, r2)| {
            r1.iter()
                .map(|(j, x)| (j, *x))
                .chain(r2.iter().map(|(j, x)| (j + c1, *x)))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    csr_from_rows(vec, c1 + m2.cols())
}

/// Multi-view spectral embedding.
#[pyfunction]
pub(crate) fn multi_spectral_embedding<'py>(
    py: Python<'py>,
    anndata: Vec<AnnDataLike>,
    selected_features: Vec<Bound<'_, PyAny>>,
    weights: Vec<f64>,
    n_components: usize,
    random_state: i64,
) -> Result<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>)> {
    info!("Compute normalized views...");
    let mats: Vec<_> = anndata
        .into_iter()
        .zip(selected_features.into_iter())
        .map(|(a, s)| {
            macro_rules! get_mat {
                ($data:expr) => {{
                    let slice = pyanndata::data::to_select_elem(&s, $data.n_vars()?)
                        .expect("Invalid feature selection");
                    let mut mat: CsrMatrix<f64> = $data
                        .x()?
                        .slice_axis_cast(1, slice)?
                        .context("X is empty")?;
                    ensure!(mat.is_csr(), "X must be a CSR matrix");
                    let feature_weights = idf(&mat);

                    // feature weighting and L2 norm normalization.
                    normalize(&mut mat, &feature_weights);
                    let norm = if mat.rows() <= 2000 {
                        frobenius_norm(&mat)
                    } else {
                        frobenius_norm(&sample_csr(&mat, 2000)?)
                    };
                    anyhow::Ok((norm, mat))
                }};
            }
            crate::with_anndata!(&a, get_mat)
        })
        .try_collect()?;
    let ws = mats
        .iter()
        .map(|x| x.0)
        .zip(weights.iter())
        .map(|(n, w)| w / n)
        .collect::<Vec<_>>();
    let w_sum = ws.iter().sum::<f64>();
    let mat = mats
        .into_iter()
        .zip(ws.into_iter())
        .map(|((_, mut mat), w)| {
            let w = (w / w_sum).sqrt();
            mat.data_mut().iter_mut().for_each(|x| *x *= w);
            mat
        })
        .reduce(|a, b| hstack(a, b))
        .unwrap();

    info!("Compute embedding...");
    let (evals, evecs, _) = spectral_mf(mat, n_components, random_state)?;
    Ok((
        PyArray1::from_owned_array(py, evals),
        PyArray2::from_owned_array(py, evecs),
    ))
}

fn frobenius_norm(x: &CsrMatrix<f64>) -> f64 {
    let sum: f64 = Python::attach(|py| {
        let fun: Py<PyAny> = PyModule::from_code(
            py,
            c_str!(
                "def f(X):
                import numpy as np
                return np.power(X @ X.T, 2).sum()"
            ),
            c_str!(""),
            c_str!(""),
        )?
        .getattr("f")?
        .into();
        let args = (PyArrayData::from(ArrayData::from(x)),);
        fun.call1(py, args)?.extract(py)
    })
    .unwrap();
    (sum - x.rows() as f64).sqrt()
}

fn sample_csr(mat: &CsrMatrix<f64>, n: usize) -> Result<CsrMatrix<f64>> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(2023);
    let idx = rand::seq::index::sample(&mut rng, mat.rows(), n).into_vec();
    mat.select_axis(0, SelectInfoElem::from(idx))
}
