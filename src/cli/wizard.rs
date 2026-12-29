//! Keyboard-driven launcher for terminal sessions.

use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::process::ExitCode;

use coordsfinder::VERSION;
use coordsfinder::search::Search;
use crossterm::event::{self, Event, KeyEventKind};
use crossterm::terminal as console;
use inquire::ui::RenderConfig;
use inquire::{InquireError, Select, Text};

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
///
/// Sets `pause` when the caller should wait for a key before closing. Explicit
/// exits and interrupts skip the pause.
pub(super) fn run(terminal: Terminal, pause: &mut bool) -> Result<ExitCode, String> {
    if !is_available() {
        return Err(
            "the interactive launcher needs a terminal. Use 'scan' or 'inspect' for piped input."
                .to_owned(),
        );
    }
    *pause = true;
    match launch(terminal) {
        Ok(Some(code)) => {
            *pause = code != ExitCode::from(130);
            Ok(code)
        }
        Ok(None) => {
            *pause = false;
            Ok(ExitCode::SUCCESS)
        }
        Err(error) => match error.downcast_ref::<InquireError>() {
            Some(InquireError::OperationCanceled) => {
                *pause = false;
                Ok(ExitCode::SUCCESS)
            }
            Some(InquireError::OperationInterrupted) => {
                *pause = false;
                Ok(ExitCode::from(130))
            }
            _ => Err(error.to_string()),
        },
    }
}

/// Guides the user through a single action and returns to the shell afterward.
///
/// Returns `None` when the user chooses Exit from the main menu.
fn launch(terminal: Terminal) -> Result<Option<ExitCode>, Box<dyn Error>> {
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
        Action::Scan => return Ok(Some(guided_scan(theme, terminal)?)),
        Action::Inspect => {
            report::inspect(&prompt_search(theme, terminal)?, Backend::Auto, terminal)?
        }
        Action::Rules => report::rules(terminal)?,
        Action::Exit => return Ok(None),
    }
    Ok(Some(ExitCode::SUCCESS))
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

/// Previews the search and collects scan settings.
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
    let output = Text::new("Append matches to file")
        .with_help_message("Enter a path or leave blank to skip")
        .with_render_config(theme)
        .prompt()?;
    let output = path_input(&output);
    let options = ScanOptions {
        backend,
        output: (!output.as_os_str().is_empty()).then(|| output.to_owned()),
        ..ScanOptions::default()
    };
    Ok(scan::run(&search, &options, terminal)?)
}

/// Reads a key without echo or requiring Enter, then restores terminal input.
pub(super) fn wait_for_key(terminal: Terminal) -> io::Result<()> {
    writeln!(terminal.stderr(), "\nPress any key to close…")?;
    console::enable_raw_mode()?;
    let key_result = loop {
        match event::read() {
            Ok(Event::Key(key)) if key.kind == KeyEventKind::Press => break Ok(()),
            Ok(_) => {}
            Err(error) => break Err(error),
        }
    };
    console::disable_raw_mode()?;
    key_result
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
