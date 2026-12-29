//! Command-line entry points for the CoordsFinder binary.

use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::builder::Styles;
use clap::{Args, CommandFactory, Parser, Subcommand, ValueEnum};
use coordsfinder::VERSION;
use coordsfinder::search::Search;

mod report;
mod results;
mod scan;
mod wizard;

use report::{ACCENT, ERROR, HEADING, MUTED, Terminal};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
enum Backend {
    /// Use a compatible GPU when available and fall back to CPU.
    #[default]
    Auto,
    /// Use the multithreaded CPU backend.
    Cpu,
    /// Require a compatible wgpu adapter.
    Gpu,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
enum OutputFormat {
    /// Aligned coordinates for reading in the terminal.
    #[default]
    Table,
    /// One JSON object per match, with null for unknown heights.
    Jsonl,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
enum ProgressMode {
    /// Live in a terminal and periodic in logs. Honor config verbosity.
    #[default]
    Auto,
    /// Write progress as separate lines.
    Log,
    /// Hide progress updates.
    Off,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
enum ColorMode {
    /// Detect color support for each stream.
    #[default]
    Auto,
    /// Force color in human-readable output.
    Always,
    /// Disable color.
    Never,
}

const HELP_STYLE: Styles = Styles::styled()
    .header(HEADING)
    .usage(HEADING)
    .literal(ACCENT)
    .placeholder(MUTED)
    .error(ERROR);
#[derive(Debug, Parser)]
#[command(
    name = "coordsfinder",
    version = VERSION,
    about = "Find Minecraft coordinates from observed block patterns",
    after_help = "Pass a config directly to scan, or run without arguments in a terminal to open the launcher.\nSee 'coordsfinder scan --help' for scan options.",
    disable_version_flag = true,
    styles = HELP_STYLE,
    defer(hide_root_scan_options)
)]
struct Options {
    /// TOML, JSON, or legacy .conf file. Use - for stdin.
    config: Option<PathBuf>,

    #[command(flatten)]
    scan: ScanOptions,

    /// Color in human-readable output.
    #[arg(long, global = true, value_enum, default_value = "auto")]
    color: ColorMode,

    /// Print version information.
    #[arg(short = 'v', short_alias = 'V', long, action = clap::ArgAction::Version)]
    version: (),

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run a search and stream matching coordinates.
    Scan {
        /// TOML, JSON, or legacy .conf file. Use - for stdin.
        config: PathBuf,

        #[command(flatten)]
        options: ScanOptions,
    },
    /// Validate a config and preview its search plans.
    Inspect {
        /// TOML, JSON, or legacy .conf file. Use - for stdin.
        config: PathBuf,

        /// Which backend plans to show. Auto previews both.
        #[arg(short, long, value_enum, default_value = "auto")]
        backend: Backend,
    },
    /// Browse the rule IDs supported by schema v2.
    Rules,
    /// Open the interactive launcher.
    Interactive,
}

#[derive(Debug, Default, Eq, PartialEq, Args)]
struct ScanOptions {
    /// Compute backend.
    #[arg(short, long, value_enum, default_value = "auto")]
    backend: Backend,

    /// Maximum CPU workers. Defaults to available hardware parallelism.
    #[arg(short, long, value_name = "N")]
    threads: Option<NonZeroUsize>,

    /// Append a plain copy of the matches to this file.
    #[arg(short, long, value_name = "FILE")]
    output: Option<PathBuf>,

    /// Result format for stdout and the optional file.
    #[arg(short, long, value_enum, default_value = "table")]
    format: OutputFormat,

    /// Progress display on stderr.
    #[arg(long, value_enum, default_value = "auto")]
    progress: ProgressMode,
}

/// Keeps scan options accepted at the root while documenting them under `scan`.
fn hide_root_scan_options(mut command: clap::Command) -> clap::Command {
    let scan_group = ScanOptions::group_id().expect("ScanOptions has an argument group");
    let scan_args: Vec<_> = command
        .get_groups()
        .find(|group| group.get_id() == &scan_group)
        .expect("ScanOptions is flattened into the root command")
        .get_args()
        .cloned()
        .collect();
    for id in scan_args {
        command = command.mut_arg(id, |arg| arg.hide(true));
    }
    command
}

/// Loads a config from an explicit file path or from stdin when the path is `-`.
fn load_search(path: &Path, terminal: Terminal) -> Result<Search, String> {
    if path.as_os_str() != "-" {
        return Search::load(path);
    }
    Search::parse(&read_stdin(terminal)?, "stdin")
}

/// Loads piped input when no path was given, leaving empty input for the help screen.
fn load_default_search(terminal: Terminal) -> Result<Option<Search>, String> {
    if io::stdin().is_terminal() {
        return Ok(None);
    }
    let text = read_stdin(terminal)?;
    if text.trim().is_empty() {
        return Ok(None);
    }
    Search::parse(&text, "stdin").map(Some)
}

/// Prompts for pasted input on terminals and reads redirected input through the end of the stream.
fn read_stdin(terminal: Terminal) -> Result<String, String> {
    let stdin = io::stdin();
    if stdin.is_terminal() {
        let mut out = terminal.stderr().lock();
        writeln!(
            out,
            "Paste a config, then type EOF on its own line and press Enter."
        )
        .and_then(|()| out.flush())
        .map_err(report::output_error)?;
        drop(out);
        return read_terminal_config(stdin.lock())
            .map_err(|error| format!("could not read stdin: {error}"));
    }
    let mut text = String::new();
    stdin
        .lock()
        .read_to_string(&mut text)
        .map_err(|error| format!("could not read stdin: {error}"))?;
    Ok(text)
}

/// Reads the pasted text up to an exact EOF line or the end of the stream.
fn read_terminal_config(mut input: impl BufRead) -> io::Result<String> {
    let mut text = String::new();
    loop {
        let start = text.len();
        if input.read_line(&mut text)? == 0 {
            break;
        }
        if text[start..].trim_end_matches(['\r', '\n']) == "EOF" {
            text.truncate(start);
            break;
        }
    }
    Ok(text)
}

/// Runs a positional scan, a subcommand, or the interactive launcher.
///
/// Sets `pause` when the interactive launcher takes over the terminal.
fn run(options: Options, terminal: Terminal, pause: &mut bool) -> Result<ExitCode, String> {
    let has_scan_args = options.scan != ScanOptions::default();
    if options.command.is_some() && (options.config.is_some() || has_scan_args) {
        return Err("pass command-specific options after the subcommand".to_owned());
    }
    let (config, scan_options) = match options.command {
        Some(Command::Scan { config, options }) => (Some(config), options),
        Some(Command::Inspect { config, backend }) => {
            let search = load_search(&config, terminal)?;
            report::inspect(&search, backend, terminal)?;
            return Ok(ExitCode::SUCCESS);
        }
        Some(Command::Rules) => {
            report::rules(terminal).map_err(report::output_error)?;
            return Ok(ExitCode::SUCCESS);
        }
        Some(Command::Interactive) => return wizard::run(terminal, pause),
        None if options.config.is_none() && !has_scan_args && wizard::is_available() => {
            return wizard::run(terminal, pause);
        }
        None => (options.config, options.scan),
    };
    let search = match config.as_deref() {
        Some(path) => Some(load_search(path, terminal)?),
        None => load_default_search(terminal)?,
    };
    let Some(search) = search else {
        Options::command()
            .print_long_help()
            .map_err(report::output_error)?;
        return Ok(ExitCode::SUCCESS);
    };
    report::search(&mut terminal.stderr(), &search).map_err(report::output_error)?;
    scan::run(&search, &scan_options, terminal)
}

/// Parses the command line and converts application failures into exit codes.
pub(crate) fn main() -> ExitCode {
    let options = Options::parse();
    let terminal = Terminal::new(options.color);
    let mut pause = false;
    let code = match run(options, terminal, &mut pause) {
        Ok(code) => code,
        Err(error) => {
            let _ = writeln!(terminal.stderr(), "{ERROR}Error{ERROR:#}  {error}");
            ExitCode::FAILURE
        }
    };
    if pause {
        if let Err(error) = wizard::wait_for_key(terminal) {
            let _ = writeln!(terminal.stderr(), "{ERROR}Error{ERROR:#}  {error}");
            return ExitCode::FAILURE;
        }
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks that both lengths of top-level help defer scan options to the scan command.
    #[test]
    fn documents_scan_options_only_under_scan_help() {
        let short_help = Options::command().render_help().to_string();
        let long_help = Options::command().render_long_help().to_string();
        let scan_help = Options::try_parse_from(["coordsfinder", "scan", "--help"])
            .unwrap_err()
            .to_string();

        for flag in [
            "--backend",
            "--threads",
            "--output",
            "--format",
            "--progress",
        ] {
            assert!(!short_help.contains(flag), "{flag} in short root help");
            assert!(!long_help.contains(flag), "{flag} in long root help");
            assert!(scan_help.contains(flag), "{flag} missing from scan help");
        }
    }

    /// Checks that only an exact EOF line ends a paste and that subsequent input stays unread.
    #[test]
    fn reads_terminal_config_through_eof_line() {
        let mut input = &b"schema = 2\r\n\r\n EOF\r\n# EOF\r\nEOF\r\nnext\n"[..];
        assert_eq!(
            read_terminal_config(&mut input).unwrap(),
            "schema = 2\r\n\r\n EOF\r\n# EOF\r\n"
        );
        assert_eq!(input, b"next\n");
    }

    /// Checks that a config path and scan options work without a subcommand.
    #[test]
    fn parses_direct_scan_options() {
        let args =
            Options::try_parse_from(["coordsfinder", "-b", "cpu", "-t", "4", "example.conf"])
                .unwrap();
        assert!(args.command.is_none());
        assert_eq!(args.config.as_deref(), Some(Path::new("example.conf")));
        assert_eq!(args.scan.backend, Backend::Cpu);
        assert_eq!(args.scan.threads.map(NonZeroUsize::get), Some(4));
    }

    /// Checks that scan options also work with a piped config.
    #[test]
    fn parses_piped_scan_options() {
        let args = Options::try_parse_from([
            "coordsfinder",
            "scan",
            "-",
            "--backend",
            "cpu",
            "--threads",
            "4",
            "--format",
            "jsonl",
            "--output",
            "matches.jsonl",
            "--color",
            "never",
        ])
        .unwrap();
        let Some(Command::Scan { config, options }) = args.command else {
            panic!("expected a scan");
        };
        assert_eq!(config, Path::new("-"));
        assert_eq!(options.backend, Backend::Cpu);
        assert_eq!(options.threads.map(NonZeroUsize::get), Some(4));
        assert_eq!(options.format, OutputFormat::Jsonl);
        assert_eq!(options.output.as_deref(), Some(Path::new("matches.jsonl")));
        assert_eq!(args.color, ColorMode::Never);
    }

    /// Checks that clap rejects a CPU worker count of zero.
    #[test]
    fn rejects_zero_threads() {
        assert!(
            Options::try_parse_from(["coordsfinder", "scan", "example.conf", "--threads", "0"])
                .is_err()
        );
    }
}
