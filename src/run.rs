//! The entry point used by the binary: learn distributions from queries. Solving goes through
//! [`crate::search`]; learning moves to its own API next, and this module goes with it.

use crate::args::Args;
use crate::learner::Learner;

pub fn learn(args: Args) {
    let input = args.input().clone();
    if args.statistics() {
        let mut learner = Learner::<true>::new(input, &args);
        learner.train(&args);
    } else {
        let mut learner = Learner::<false>::new(input, &args);
        learner.train(&args);
    };
}
