use crate::utils::CsrMatrix;
use itertools::Itertools;
use rayon::iter::{ParallelBridge, ParallelIterator};

pub trait InverseDocumentFrequency {
    /// Compute inverse document frequency (IDF) for a given sparse matrix.
    /// The input matrix is expected to be in CSR format,
    /// where each column represents a document and each row represents a term.
    /// The IDF is computed as `log(N / df)`, where `N` is the total number of documents
    /// and `df` is the document frequency of the term.
    /// If a term appears in all documents, its IDF is set to log(N / (N - 1)).
    /// If a term does not appear in any document, its IDF is set to log(N / 1) to
    /// avoid division by zero.
    fn idf(self) -> Vec<f64>;
}

/*
impl InverseDocumentFrequency for &CsrMatrix<f64> {
    fn idf(self) -> Vec<f64> {
        let mut idf = vec![0.0; self.cols()];
        // Compute document frequency for each term
        self.indices().iter().for_each(|i| idf[*i as usize] += 1.0);
        let n = self.rows() as f64;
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
}
    */

impl<I: Iterator<Item = CsrMatrix<f64>>> InverseDocumentFrequency for I {
    fn idf(self) -> Vec<f64> {
        let mut iter = self.peekable();
        let mut idf = vec![0.0; iter.peek().unwrap().cols()];
        let mut n = 0.0;
        iter.for_each(|mat| {
            mat.indices().iter().for_each(|i| idf[*i as usize] += 1.0);
            n += mat.rows() as f64;
        });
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
}

// idf_from_chunks that parallelizes the counting step
pub fn idf_from_chunks_parallel<I>(input: I) -> Vec<f64>
where
    I: IntoIterator<Item = CsrMatrix<f64>>,
{
    let mut idf: Option<Vec<f64>> = None;
    let mut n = 0.0;
    for mat in input {
        let ncols = mat.cols();
        if idf.is_none() {
            idf = Some(vec![0.0; ncols]);
        }
        let local: Vec<f64> = mat
            .outer_iterator()
            .par_bridge()
            .map(|row| {
                let mut local = vec![0.0; ncols];
                for i in row.indices() {
                    local[*i as usize] += 1.0;
                }
                local
            })
            .reduce(
                || vec![0.0; ncols],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        if let Some(ref mut idf_vec) = idf {
            for (x, y) in idf_vec.iter_mut().zip(local) {
                *x += y;
            }
        }
        n += mat.rows() as f64;
    }
    let idf = idf.unwrap_or_default();
    if idf.iter().all_equal() {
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Matrix where every row has the first `filled` of `cols` columns set.
    fn filled_csr_matrix(rows: usize, cols: usize, filled: usize) -> CsrMatrix<f64> {
        let indptr = (0..=rows).map(|i| (i * filled) as u64).collect();
        let indices = (0..rows).flat_map(|_| 0..filled as u64).collect();
        CsrMatrix::new((rows, cols), indptr, indices, vec![1.0; rows * filled])
    }

    #[test]
    fn test_idf_parallel_matches_sequential() {
        // all columns equal count → all 1.0
        let uniform = filled_csr_matrix(50, 30, 30);
        assert_eq!(std::iter::once(uniform.clone()).idf(), vec![1.0; 30]);
        assert_eq!(idf_from_chunks_parallel([uniform]), vec![1.0; 30]);

        // half the columns empty, split into chunks
        let chunks = vec![filled_csr_matrix(40, 20, 10), filled_csr_matrix(7, 20, 10)];
        let seq = chunks.clone().into_iter().idf();
        assert_eq!(idf_from_chunks_parallel(chunks), seq);
        assert_eq!(seq[0], (47f64 / 46.0).ln());
        assert_eq!(seq[19], 47f64.ln());
    }
}
