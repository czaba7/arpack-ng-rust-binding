use arpack_ng_binding::{Error, Which, ndarray as arpack_ndarray};
use env_logger::{Builder, Env};

const N: usize = 100;

fn main() -> Result<(), Error> {
    Builder::from_env(Env::default().default_filter_or("warn")).init();

    let (val, _vec) = arpack_ndarray::eigenvectors(
        |v1, mut v2| {
            for i in 0..N {
                v2[i] = v1[(i + 1) % N] + v1[(i + N - 1) % N];
            }
        },
        N,
        &Which::LargestRealPart,
        2,
        10,
        100,
        None,
    )?;
    println!("{}", val);

    Ok(())
}
