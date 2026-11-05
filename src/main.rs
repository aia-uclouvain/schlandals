use clap::Parser;
use schlandals::args::Args;

fn main() {
    let args = Args::parse();
    if args.learning() {
        schlandals::learn(args);
    } else {
        schlandals::solve(args);
    }
}
