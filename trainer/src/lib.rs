//! Tianji NNUE trainer: data conversion, bullet training, TJNN export and a reference evaluator.

pub mod args;
pub mod convert;
pub mod layouts;
/// Bullet-free TJNN reader/writer and scalar reference inference (DESIGN.md).
pub mod tjnn;
pub mod train;

#[cfg(all(feature = "cpu", feature = "cuda"))]
compile_error!(
    "features `cpu` and `cuda` are mutually exclusive: build CUDA with `--no-default-features --features cuda`"
);
#[cfg(not(any(feature = "cpu", feature = "cuda")))]
compile_error!("enable one bullet backend: `cpu` (default) or `cuda` (`--no-default-features --features cuda`)");
