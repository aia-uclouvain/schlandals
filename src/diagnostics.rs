//! A switchable sink for structured events, written as JSON lines for offline analysis.
//!
//! # Purpose
//!
//! Statistics of a run (the size of the problem after preprocessing, the bounds after each
//! iteration, the number of nodes of the search) are recorded with `data_log!`, one JSON object
//! per line, and read back afterwards (`pd.read_json(path, lines=True)`). The library never prints
//! them. While no sink is enabled a call site costs one relaxed atomic load: its arguments are not
//! evaluated and nothing is allocated, so call sites can stay in the search.
//!
//! The contract:
//!
//! - There is one process-wide sink. [`enable`] opens it (truncating the file) and fails if one
//!   is already open, so a log is never silently replaced; [`disable`] flushes and closes it.
//! - Every event is flushed as it is recorded. A crash loses at most the line being written, and
//!   a forgotten [`disable`] loses nothing (a `static` never runs its destructor).
//! - A diagnostics failure never aborts the run: if writing fails (disk full, file removed), one
//!   warning is logged and the sink is closed, so recording stops instead of failing repeatedly.
//! - A value that cannot be serialised (a non-finite float, say) is recorded as `null`.
//! - Statistics of the search (node counts, cache accesses) are only counted while a sink is
//!   enabled when the search starts.
//!
//! # Events
//!
//! Each line has an `"event"` field naming its kind, plus the fields given at the call site.
//! Scripts read the events by name (the Python tests read the `search` event), so changing them
//! is a change to that interface.
//!
//! - `build_info` (written by [`enable`], always the first line): `version`, `profile` (`debug`
//!   or `release`) and `target` (architecture and operating system).
//! - `preprocessing` (end of preprocessing, when the problem is reduced): `probability_in`, the
//!   product of the weights of the values that preprocessing forced and of the remaining masses
//!   of the distributions it left in no clause, by which the bounds of the search are multiplied
//!   (rounded down); the numbers of `variables`, `clauses` and `distributions`
//!   before and after (`*_before`, `*_after`); `elapsed_s`.
//! - `discrepancy_iteration` (limited discrepancy search, after each iteration): `discrepancy`,
//!   `lower_bound`, `upper_bound`, `epsilon` and `elapsed_s`.
//! - `search` (end of a search or a compilation that went past preprocessing, or that found the
//!   problem unsatisfiable during it): `lower_bound`, `upper_bound`, `or_nodes`, `and_nodes`,
//!   `cache_hit_rate` (in percent), `mean_decomposition` (the mean number of components of an
//!   AND node), `unsat` (the number of branches found unsatisfiable), `learned_clauses`,
//!   `peak_cache_mb` (the largest memory of the cache during the run, as estimated for the
//!   memory limit, see [`crate::search::SearchConfig::with_memory_limit`]; it was
//!   `peak_memory_mb`, the memory of the process, before 0.2) and `elapsed_s`.
//! - `compilation` (end of a compilation): `nodes` (of the exact or the lower-bound circuit),
//!   `upper_nodes` (of the upper-bound circuit, null for an exact compilation), `complete` (false
//!   when the compilation gave bounds) and `elapsed_s`.
//!
//! Nothing is recorded unless the caller opens a sink: solving never starts one itself.
//!
//! # Design notes
//!
//! Taken from aicad, so that the two libraries log alike.
//!
//! - **Fields are named after their identifier.** `data_log!("e", n = 3)` writes `"n": 3`, so a
//!   call site reads like the line it produces. A field named `event`, or given twice, would
//!   overwrite another one; the macro panics with the field's name instead (only when a sink is
//!   enabled, so the mistake shows up the first time a log is recorded).
//! - **One global sink.** Threading a handle through the solver would touch every signature for a
//!   facility that is off by default; the price is the single-sink rule above.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// The open data log.
struct Sink {
    /// The log file, flushed after every event.
    writer: BufWriter<File>,
    /// Where the log is written, for error messages.
    path: PathBuf,
}

/// Whether a sink is open. Read without locking by every call site, so that a disabled log costs
/// one relaxed load.
static ENABLED: AtomicBool = AtomicBool::new(false);
/// The process-wide sink, if one is open. `ENABLED` is true exactly while this holds a sink.
static SINK: Mutex<Option<Sink>> = Mutex::new(None);

/// The sink, usable even if a thread panicked while holding it: the worst case is one truncated
/// line, and a diagnostics facility must not turn that into a second panic.
fn lock_sink() -> MutexGuard<'static, Option<Sink>> {
    SINK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether a sink is open, that is, whether an event would be recorded.
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Starts recording to `path`, truncating it. Fails, without touching either file, if a sink is
/// already open (see the module documentation) or if `path` cannot be created.
pub fn enable(path: &Path) -> crate::error::Result<()> {
    let mut sink = lock_sink();
    if let Some(open) = sink.as_ref() {
        return Err(crate::error::Error::invalid_argument(format!(
            "cannot record to {}: a data log is already being written to {}; disable it first",
            path.display(),
            open.path.display()
        )));
    }
    let file =
        File::create(path).map_err(|e| crate::error::Error::io("create the data log", path, e))?;
    *sink = Some(Sink {
        writer: BufWriter::new(file),
        path: path.to_path_buf(),
    });
    ENABLED.store(true, Ordering::Relaxed);
    drop(sink);
    data_log!(
        "build_info",
        version = env!("CARGO_PKG_VERSION"),
        profile = if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
    );
    Ok(())
}

/// Flushes and closes the sink; does nothing if none is open.
pub fn disable() {
    ENABLED.store(false, Ordering::Relaxed);
    if let Some(mut open) = lock_sink().take()
        && let Err(e) = open.writer.flush()
    {
        log::warn!("failed to flush the data log {}: {e}", open.path.display());
    }
}

/// Writes `value` as one line and flushes it. On a write error, logs one warning and closes the
/// sink (see the module documentation).
pub(crate) fn record(value: serde_json::Value) {
    let mut sink = lock_sink();
    let Some(open) = sink.as_mut() else {
        return;
    };
    // Serialising a `Value` cannot fail: its keys are strings and it holds no non-finite float
    // (`serde_json::to_value` already turned those into `null`).
    let line = value.to_string();
    let result = writeln!(open.writer, "{line}").and_then(|()| open.writer.flush());
    if let Err(e) = result {
        log::warn!(
            "writing the data log {} failed ({e}); recording stops",
            open.path.display()
        );
        ENABLED.store(false, Ordering::Relaxed);
        *sink = None;
    }
}

/// Records one event when a sink is enabled, and does nothing (one atomic load, arguments not
/// evaluated) otherwise. `event` names the kind; each `key = value` becomes a field of the same
/// JSON object. See the module documentation for the field rules.
///
/// ```ignore
/// data_log!("discrepancy_iteration", discrepancy = d, lower_bound = lb, upper_bound = ub);
/// ```
macro_rules! data_log {
    ($event:expr, $($key:ident = $value:expr),+ $(,)?) => {
        if $crate::diagnostics::is_enabled() {
            let mut map = serde_json::Map::new();
            map.insert("event".to_string(), serde_json::Value::from($event));
            $(
                let previous = map.insert(
                    stringify!($key).to_string(),
                    serde_json::to_value(&$value).unwrap_or(serde_json::Value::Null),
                );
                assert!(
                    previous.is_none(),
                    "data_log!(\"{}\"): the field `{}` is given twice or clashes with the reserved field `event`",
                    $event,
                    stringify!($key),
                );
            )+
            $crate::diagnostics::record(serde_json::Value::Object(map));
        }
    };
}
pub(crate) use data_log;

#[cfg(test)]
mod tests {
    use super::*;

    // The sink is process-wide, so the tests that open it run one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn lines(path: &Path) -> Vec<serde_json::Value> {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[test]
    fn events_are_written_as_json_lines_after_the_build_info() {
        let _guard = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("log.jsonl");
        enable(&path).unwrap();
        assert!(is_enabled());
        data_log!("test_event", nodes = 3usize, bound = 0.5f64, name = "x");
        disable();
        assert!(!is_enabled());
        let events = lines(&path);
        assert_eq!(2, events.len());
        assert_eq!("build_info", events[0]["event"]);
        assert_eq!(env!("CARGO_PKG_VERSION"), events[0]["version"]);
        assert_eq!("test_event", events[1]["event"]);
        assert_eq!(3, events[1]["nodes"]);
        assert_eq!(0.5, events[1]["bound"]);
        assert_eq!("x", events[1]["name"]);
    }

    #[test]
    fn nothing_is_written_while_disabled_and_arguments_are_not_evaluated() {
        let _guard = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        let mut evaluated = false;
        data_log!(
            "never",
            value = {
                evaluated = true;
                1
            }
        );
        assert!(!evaluated);
    }

    #[test]
    fn a_second_sink_is_refused() {
        let _guard = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        let dir = tempfile::tempdir().unwrap();
        enable(&dir.path().join("first.jsonl")).unwrap();
        let second = enable(&dir.path().join("second.jsonl"));
        disable();
        assert!(matches!(
            second,
            Err(crate::error::Error::InvalidArgument(_))
        ));
        assert!(!dir.path().join("second.jsonl").exists());
    }

    #[test]
    fn non_finite_values_are_written_as_null() {
        let _guard = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("log.jsonl");
        enable(&path).unwrap();
        data_log!("nan", value = f64::NAN);
        disable();
        assert!(lines(&path)[1]["value"].is_null());
    }
}
