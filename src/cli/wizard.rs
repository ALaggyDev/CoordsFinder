//! Keyboard-driven launcher for terminal sessions.

use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::process::ExitCode;

use coordsfinder::VERSION;
use coordsfinder::search::Search;
use inquire::ui::RenderConfig;
use inquire::{Confirm, InquireError, Select, Text};

use super::report::{self, Terminal, WARNING};
use super::{Backend, ScanOptions, load_search, scan};

enum Action {
    Scan,
    Inspect,
    Rules,
    Exit,
}

impl Display for Action {
    /// Labels the main menu choices with the task each one performs.
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Scan => "Run a coordinate search",
            Self::Inspect => "Inspect a configuration",
            Self::Rules => "Browse supported rules",
            Self::Exit => "Exit",
        })
    }
}

impl Display for Backend {
    /// Labels backend choices with their execution behavior.
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Auto => "Automatic  ·  GPU when available",
            Self::Cpu => "CPU  ·  multithreaded",
            Self::Gpu => "GPU  ·  require a compatible adapter",
        })
    }
}

/// Checks that the launcher can read keyboard input and draw its prompts.
pub(super) fn is_available() -> bool {
    io::stdin().is_terminal() && Terminal::supports_interaction()
}

/// Starts the launcher and handles escape and interrupt as normal exits.
pub(super) fn run(terminal: Terminal) -> Result<ExitCode, String> {
    if !is_available() {
        return Err(
            "the interactive launcher needs a terminal. Use 'scan' or 'inspect' for piped input."
                .to_owned(),
        );
    }
    match launch(terminal) {
        Ok(code) => Ok(code),
        Err(error) => match error.downcast_ref::<InquireError>() {
            Some(InquireError::OperationCanceled) => Ok(ExitCode::SUCCESS),
            Some(InquireError::OperationInterrupted) => Ok(ExitCode::from(130)),
            _ => Err(error.to_string()),
        },
    }
}

/// Guides the user through a single action and returns to the shell afterward.
fn launch(terminal: Terminal) -> Result<ExitCode, Box<dyn Error>> {
    let theme = if terminal.stderr_has_color() {
        RenderConfig::default_colored()
    } else {
        RenderConfig::empty()
    };
    report::section(&mut terminal.stderr(), &format!("CoordsFinder v{VERSION}"))?;
    let action = Select::new(
        "What would you like to do?",
        vec![Action::Scan, Action::Inspect, Action::Rules, Action::Exit],
    )
    .without_filtering()
    .with_help_message("↑/↓ move  ·  Enter select  ·  Esc exit")
    .with_render_config(theme)
    .prompt()?;

    match action {
        Action::Scan => return guided_scan(theme, terminal),
        Action::Inspect => {
            report::inspect(&prompt_search(theme, terminal)?, Backend::Auto, terminal)?
        }
        Action::Rules => report::rules(terminal)?,
        Action::Exit => {}
    }
    Ok(ExitCode::SUCCESS)
}

/// Prompts for a config until it loads or the user leaves the wizard.
fn prompt_search(theme: RenderConfig<'_>, terminal: Terminal) -> Result<Search, Box<dyn Error>> {
    let mut input = String::new();
    loop {
        input = Text::new("Configuration file")
            .with_initial_value(&input)
            .with_placeholder("path/to/search.toml")
            .with_help_message("Enter a config path or - to paste a config")
            .with_render_config(theme)
            .prompt()?;
        let path = path_input(&input);
        match load_search(path, terminal) {
            Ok(search) => return Ok(search),
            Err(error) => writeln!(
                terminal.stderr(),
                "{WARNING}Could not load config{WARNING:#}  {error}"
            )?,
        }
    }
}

/// Previews the search, selects the backend, and confirms the scan.
fn guided_scan(theme: RenderConfig<'_>, terminal: Terminal) -> Result<ExitCode, Box<dyn Error>> {
    let search = prompt_search(theme, terminal)?;
    report::search(&mut terminal.stderr(), &search)?;
    writeln!(terminal.stderr())?;
    let backend = Select::new(
        "Compute backend",
        vec![Backend::Auto, Backend::Cpu, Backend::Gpu],
    )
    .without_filtering()
    .with_help_message("↑/↓ move  ·  Enter select  ·  Esc exit")
    .with_render_config(theme)
    .prompt()?;
    let options = ScanOptions {
        backend,
        ..ScanOptions::default()
    };
    if !Confirm::new("Start this scan?")
        .with_default(true)
        .with_render_config(theme)
        .prompt()?
    {
        return Ok(ExitCode::SUCCESS);
    }
    Ok(scan::run(&search, &options, terminal)?)
}

/// Accepts unquoted paths and paths pasted with shell-style outer quotes.
fn path_input(input: &str) -> &Path {
    let text = input.trim();
    let unquoted = text
        .strip_prefix('"')
        .and_then(|path| path.strip_suffix('"'))
        .or_else(|| {
            text.strip_prefix('\'')
                .and_then(|path| path.strip_suffix('\''))
        })
        .unwrap_or(text);
    Path::new(unquoted)
}
