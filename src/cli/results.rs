//! Streamed match output for terminals, files, and scripts.

use std::fs::{File, OpenOptions};
use std::io::{self, IsTerminal, Write};
use std::path::Path;

use coordsfinder::types::Match;
use serde::Serialize;

use super::OutputFormat;
use super::report::{self, HEADING, SUCCESS, Terminal};

#[derive(Serialize)]
struct Record {
    x: i32,
    y: Option<i32>,
    z: i32,
    heading: i32,
    mismatches: i32,
}

pub(super) struct Results {
    terminal: Terminal,
    format: OutputFormat,
    resolves_height: bool,
    file: Option<File>,
    file_needs_header: bool,
    count: u64,
}

impl Results {
    /// Opens an optional append destination before a scan begins.
    pub(super) fn new(
        terminal: Terminal,
        path: Option<&Path>,
        format: OutputFormat,
        resolves_height: bool,
    ) -> Result<Self, String> {
        let file = path
            .map(|path| {
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .map_err(|error| {
                        format!("could not open {} for append: {error}", path.display())
                    })
            })
            .transpose()?;
        let file_needs_header = if let Some(file) = &file {
            file.metadata()
                .map_err(|error| format!("could not read output file metadata: {error}"))?
                .len()
                == 0
        } else {
            false
        };
        Ok(Self {
            terminal,
            format,
            resolves_height,
            file,
            file_needs_header,
            count: 0,
        })
    }

    /// Returns the number of matches delivered to the requested destinations.
    pub(super) fn count(&self) -> u64 {
        self.count
    }

    /// Writes and flushes a batch without retaining results in memory.
    pub(super) fn write(&mut self, matches: &[Match]) -> Result<(), String> {
        if matches.is_empty() {
            return Ok(());
        }
        let mut stdout = self.terminal.stdout().lock();
        if self.count == 0 && self.format == OutputFormat::Table && io::stdout().is_terminal() {
            report::section(&mut stdout, "Found coordinates").map_err(report::output_error)?;
        }
        write_batch(
            &mut stdout,
            self.format,
            self.resolves_height,
            self.count == 0,
            true,
            matches,
        )
        .map_err(|error| format!("could not write matches to stdout: {error}"))?;
        if let Some(file) = &mut self.file {
            write_batch(
                file,
                self.format,
                self.resolves_height,
                self.file_needs_header,
                false,
                matches,
            )
            .map_err(|error| format!("could not write matches to the output file: {error}"))?;
            self.file_needs_header = false;
        }
        self.count += matches.len() as u64;
        Ok(())
    }
}

/// Renders a batch in the selected format, including a table header when needed.
fn write_batch(
    out: &mut impl Write,
    format: OutputFormat,
    resolves_height: bool,
    first_batch: bool,
    styled: bool,
    matches: &[Match],
) -> io::Result<()> {
    match format {
        OutputFormat::Table => {
            let heading_style = if styled { HEADING } else { Default::default() };
            let coordinate_style = if styled { SUCCESS } else { Default::default() };
            if first_batch {
                writeln!(
                    out,
                    "{heading_style}{:>11}  {:>11}  {:>11}  {:>7}  {:>10}{heading_style:#}",
                    "X", "Y", "Z", "HEADING", "MISMATCHES"
                )?;
            }
            for m in matches {
                let y = if resolves_height {
                    m.y.to_string()
                } else {
                    "?".to_owned()
                };
                writeln!(
                    out,
                    "{coordinate_style}{:>11}  {y:>11}  {:>11}{coordinate_style:#}  {:>6}°  {:>10}",
                    m.x, m.z, m.direction, m.mismatches
                )?;
            }
        }
        OutputFormat::Jsonl => {
            for m in matches {
                let record = Record {
                    x: m.x,
                    y: resolves_height.then_some(m.y),
                    z: m.z,
                    heading: m.direction,
                    mismatches: m.mismatches,
                };
                writeln!(out, "{}", serde_json::to_string(&record)?)?;
            }
        }
    }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks that offset-only matches render as unknown in both result formats.
    #[test]
    fn preserves_unknown_height_in_streamed_results() {
        let matches = [Match {
            x: -123,
            y: 0,
            z: 456,
            direction: 270,
            mismatches: 1,
        }];
        let mut table = Vec::new();
        write_batch(
            &mut table,
            OutputFormat::Table,
            false,
            true,
            false,
            &matches,
        )
        .unwrap();
        let table = String::from_utf8(table).unwrap();
        assert!(table.contains("HEADING"));
        assert!(table.contains('?'));
        assert!(!table.contains('\x1b'));

        let mut jsonl = Vec::new();
        write_batch(&mut jsonl, OutputFormat::Jsonl, false, true, true, &matches).unwrap();
        let record: serde_json::Value = serde_json::from_slice(&jsonl).unwrap();
        assert_eq!(
            record,
            serde_json::json!({"x": -123, "y": null, "z": 456, "heading": 270, "mismatches": 1})
        );
        assert_eq!(jsonl.last(), Some(&b'\n'));
    }
}
