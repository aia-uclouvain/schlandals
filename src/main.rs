use clap::Parser;
use schlandals::args::Args;

fn main() {
    let args = Args::parse();
    if args.learning() {
        schlandals::learn(args);
    } else {
        eprintln!(
            "solving moved to the library (schlandals::search::solve); \
             for the command line, use `cargo run --release --example solve -- --help`"
        );
        std::process::exit(2);
    }
}
