//! Command-line entry point and backend selection for CoordsFinder.

use std::io::{self, IsTerminal, Read};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use clap::{CommandFactory, Parser, ValueEnum};
use coordsfinder::VERSION;
use coordsfinder::backend::{cpu::CpuScanner, gpu::GpuScanner};
use coordsfinder::search::Search;
use coordsfinder::types::Match;

mod report;
use report::{Reporter, describe_plan, describe_search};

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum Backend {
    /// Prefer GPU and fall back to CPU when no compatible adapter is available.
    Auto,
    /// Use the portable multithreaded CPU implementation.
    Cpu,
    /// Use the wgpu compute implementation.
    Gpu,
}

#[derive(Debug, Parser)]
#[command(
    name = "CoordsFinder",
    version = VERSION,
    about = "Find Minecraft coordinates from observed block patterns",
    disable_version_flag = true
)]
struct Options {
    /// TOML, JSON, or legacy config. Use - for standard input.
    config: Option<PathBuf>,

    /// Execution backend.
    #[arg(short, long, value_enum, default_value_t = Backend::Auto)]
    backend: Backend,

    /// CPU worker count (defaults to the available hardware parallelism).
    #[arg(short, long)]
    threads: Option<NonZeroUsize>,

    /// Validate and summarize the config without scanning.
    #[arg(short = 'e', long)]
    validate: bool,

    /// Also append matches to this file.
    #[arg(short, long, value_name = "FILE")]
    output: Option<PathBuf>,

    /// List supported schema v2 rule IDs.
    #[arg(long, conflicts_with_all = ["config", "example"])]
    list_rules: bool,

    /// Print a runnable schema v2 TOML example.
    #[arg(long, conflicts_with = "config")]
    example: bool,

    /// Print version information.
    #[arg(short = 'v', long, action = clap::ArgAction::Version)]
    version: (),
}

/// Runtime scanner selection after auto-detection and fallback.
enum Scanner {
    Cpu(CpuScanner),
    Gpu(Box<GpuScanner>),
}

fn automatic_threads() -> usize {
    std::thread::available_parallelism()
        .map(NonZeroUsize::get)
        .unwrap_or(1)
}

fn select_scanner(options: &Options, search: &Search) -> Result<Scanner, String> {
    let threads = options
        .threads
        .map(NonZeroUsize::get)
        .unwrap_or_else(automatic_threads);
    match options.backend {
        Backend::Cpu => CpuScanner::new(threads).map(Scanner::Cpu),
        Backend::Gpu => search
            .create_gpu()
            .map(|scanner| Scanner::Gpu(Box::new(scanner))),
        Backend::Auto if search.gpu_plan().is_err() => CpuScanner::new(threads).map(Scanner::Cpu),
        Backend::Auto => match search.create_gpu() {
            Ok(scanner) => Ok(Scanner::Gpu(Box::new(scanner))),
            Err(reason) => {
                eprintln!("GPU unavailable ({reason}); falling back to CPU.");
                CpuScanner::new(threads).map(Scanner::Cpu)
            }
        },
    }
}

fn print_help() -> Result<ExitCode, String> {
    Options::command()
        .print_help()
        .map_err(|error| error.to_string())?;
    println!();
    Ok(ExitCode::SUCCESS)
}

fn run(options: Options) -> Result<ExitCode, String> {
    if options.list_rules {
        for (id, kind) in Search::supported_rules() {
            println!("{id:<25} {kind}");
        }
        return Ok(ExitCode::SUCCESS);
    }
    if options.example {
        print!("{}", include_str!("../../examples/v2.toml"));
        return Ok(ExitCode::SUCCESS);
    }
    let search = match options.config.as_deref() {
        Some(path) if path.as_os_str() != "-" => Search::load(path)?,
        None if io::stdin().is_terminal() => return print_help(),
        config => {
            let mut text = String::new();
            io::stdin()
                .read_to_string(&mut text)
                .map_err(|error| format!("could not read stdin: {error}"))?;
            if config.is_none() && text.trim().is_empty() {
                return print_help();
            }
            Search::parse(&text, "stdin")?
        }
    };
    let summary = describe_search(&search);
    if let Some(warning) = search.warning() {
        eprintln!("Warning: {warning}");
    }
    let lift = search.lift_work_items();
    let cpu_plan = || {
        Ok::<_, String>(if let Some(total) = lift {
            (
                total,
                format!(
                    "CPU bit lifting uses {total} low-16-bit X work items. Tile order does not apply."
                ),
            )
        } else {
            let plan = search.cpu_plan()?;
            (plan.total_items(), describe_plan("CPU", &plan))
        })
    };

    if options.validate {
        println!("{summary}");
        if options.backend != Backend::Gpu {
            println!("{}", cpu_plan()?.1);
        }
        if options.backend != Backend::Cpu {
            match search.gpu_plan() {
                Ok(plan) => println!("{}", describe_plan("GPU", &plan)),
                Err(reason) if options.backend == Backend::Auto => {
                    println!("GPU plan unavailable. {reason}.")
                }
                Err(reason) => return Err(reason),
            }
        }
        println!("Configuration is valid.");
        return Ok(ExitCode::SUCCESS);
    }

    eprintln!("{summary}");
    let scanner = select_scanner(&options, &search)?;
    let (total_items, plan_summary) = match &scanner {
        Scanner::Cpu(scanner) => {
            eprintln!("Backend   CPU (up to {} threads)", scanner.threads());
            cpu_plan()?
        }
        Scanner::Gpu(scanner) => {
            eprintln!(
                "Backend   wgpu/{:?} ({})",
                scanner.adapter_backend(),
                scanner.adapter_name()
            );
            let plan = search.gpu_plan()?;
            (plan.total_items(), describe_plan("GPU", &plan))
        }
    };
    eprintln!("{plan_summary}");
    let progress_unit = if lift.is_some() {
        "seed prefixes"
    } else {
        "candidates"
    };

    let cancelled = Arc::new(AtomicBool::new(false));
    let signal = Arc::clone(&cancelled);
    ctrlc::set_handler(move || signal.store(true, Ordering::Relaxed))
        .map_err(|error| format!("could not install interrupt handler: {error}"))?;

    let reporter = Reporter::new(
        total_items,
        search.settings().verbose,
        search.info().resolves_height,
        options.output.as_ref(),
    )?;
    let sink = |matches: &[Match]| reporter.report_matches(matches, &cancelled);
    let progress =
        |candidates, completed| reporter.report_progress(candidates, completed, progress_unit);
    let is_cancelled = || cancelled.load(Ordering::Relaxed);
    match scanner {
        Scanner::Cpu(scanner) => search.scan_cpu(&scanner, sink, progress, is_cancelled)?,
        Scanner::Gpu(scanner) => search.scan_gpu(&scanner, sink, progress, is_cancelled)?,
    }
    let results = reporter.results.into_inner().unwrap();
    if let Some(error) = results.error {
        return Err(error);
    }
    let elapsed = reporter.started.elapsed().as_secs_f64();
    if is_cancelled() {
        eprintln!(
            "Scan cancelled after {elapsed:.2} seconds with {} match(es).",
            results.count
        );
        return Ok(ExitCode::from(130));
    }
    eprintln!("Found {} match(es) in {elapsed:.2} seconds.", results.count);
    Ok(ExitCode::SUCCESS)
}

pub(crate) fn main() -> ExitCode {
    match run(Options::parse()) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("Error: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clap_parses_backend_and_threads() {
        let options = Options::try_parse_from([
            "coordsfinder",
            "--backend",
            "cpu",
            "--threads",
            "4",
            "--output",
            "matches.txt",
            "example.conf",
        ])
        .unwrap();
        assert_eq!(options.backend, Backend::Cpu);
        assert_eq!(options.threads.map(NonZeroUsize::get), Some(4));
        assert_eq!(options.output, Some(PathBuf::from("matches.txt")));
        assert_eq!(options.config, Some(PathBuf::from("example.conf")));
    }

    #[test]
    fn clap_rejects_zero_threads() {
        assert!(
            Options::try_parse_from(["coordsfinder", "--threads", "0", "example.conf"]).is_err()
        );
    }
}
