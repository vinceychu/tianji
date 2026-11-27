//! `tj-eval --net <file.tjnn> --fen "<fen>" [--fen ...] [--verbose]`
//! Scalar reference evaluation (DESIGN.md); prints centipawns from the side to move.
//! Uses only `tianji_trainer::tjnn` (no bullet code).

use tianji_trainer::{
    args::Args,
    tjnn::{Net, Position},
};

fn main() {
    if let Err(e) = run() {
        eprintln!("tj-eval: {e}");
        eprintln!("usage: tj-eval --net <file.tjnn> --fen \"<fen>\" [--fen ...] [--verbose]");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let a = Args::parse(&["verbose", "help"])?;
    if a.flag("help") {
        return Err("help".into());
    }
    a.check_known(&["net", "fen", "verbose", "help"])?;
    let net = Net::load(&a.require("net")?)?;
    let fens = a.list("fen");
    if fens.is_empty() {
        return Err("missing --fen".into());
    }
    if a.flag("verbose") {
        eprintln!(
            "net: kb={} hidden={} ob={} qa={} qb={} scale={} mirror={}",
            net.kb, net.hidden, net.ob, net.qa, net.qb, net.scale, net.mirror
        );
    }
    for fen in fens {
        let pos = Position::from_fen(&fen).map_err(|e| e.to_string())?;
        let cp = net.eval(&pos);
        if a.flag("verbose") {
            println!("{cp}\t{fen}\t(bucket {}, exact {:.3})", net.out_bucket(pos.piece_count()), net.eval_f64(&pos));
        } else {
            println!("{cp}");
        }
    }
    Ok(())
}
