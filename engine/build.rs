use std::path::Path;

fn main() {
    let out = std::env::var("OUT_DIR").unwrap();
    let net = Path::new(env!("CARGO_MANIFEST_DIR")).join("../nets/default.tjnn");
    println!("cargo:rerun-if-changed=../nets/default.tjnn");
    println!("cargo:rerun-if-env-changed=TIANJI_NO_NET");
    let code = if net.exists() && std::env::var("TIANJI_NO_NET").is_err() {
        format!(
            "#[repr(C, align(64))] struct AlignedNet<T: ?Sized>(T);\n\
             static ALIGNED_NET: &AlignedNet<[u8]> = &AlignedNet(*include_bytes!({:?}));\n\
             pub static EMBEDDED_NET: &[u8] = &ALIGNED_NET.0;\n",
            net.canonicalize().unwrap()
        )
    } else {
        "pub static EMBEDDED_NET: &[u8] = &[];\n".to_string()
    };
    std::fs::write(Path::new(&out).join("embedded_net.rs"), code).unwrap();
}
