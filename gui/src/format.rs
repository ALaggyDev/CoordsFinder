//! Compact human-readable formatting for large counts and rates.

const UNITS: [&str; 7] = ["", "K", "M", "B", "T", "Q", "E"];

/// Formats a count using short scale suffixes and at most three significant digits.
///
/// Values below 1,000 stay exact. Larger values use suffixes such as `K`, `M`,
/// `B`, `T`, `Q`, and `E`, trimming trailing decimal zeros.
pub fn count(value: u64) -> String {
    if value < 1_000 {
        return value.to_string();
    }
    compact(value as f64)
}

/// Formats a per-second rate using the same scale suffixes as [`count`].
pub fn rate(value: f64) -> String {
    if !value.is_finite() || value <= 0.0 {
        return "0".to_owned();
    }
    if value < 999.5 {
        if value < 10.0 {
            return trim_fraction(&format!("{value:.1}"));
        }
        return format!("{value:.0}");
    }
    compact(value)
}

/// Scales a value of at least 1,000 to a short suffix representation.
fn compact(mut scaled: f64) -> String {
    let mut unit = 0;
    // Promote at 999.5 so rounding never produces values like `1000K`.
    while scaled >= 999.5 && unit + 1 < UNITS.len() {
        scaled /= 1_000.0;
        unit += 1;
    }
    let decimals = if scaled >= 100.0 {
        0
    } else if scaled >= 10.0 {
        1
    } else {
        2
    };
    format!(
        "{}{}",
        trim_fraction(&format!("{scaled:.decimals$}")),
        UNITS[unit]
    )
}

/// Removes a trailing decimal point and any trailing zeros after it.
fn trim_fraction(text: &str) -> String {
    if !text.contains('.') {
        return text.to_owned();
    }
    text.trim_end_matches('0').trim_end_matches('.').to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_small_counts_exact() {
        assert_eq!(count(0), "0");
        assert_eq!(count(999), "999");
    }

    #[test]
    fn uses_short_scale_suffixes() {
        assert_eq!(count(1_000), "1K");
        assert_eq!(count(1_234), "1.23K");
        assert_eq!(count(12_345), "12.3K");
        assert_eq!(count(123_456), "123K");
        assert_eq!(count(100_000_000_000), "100B");
        assert_eq!(count(12_150_000_000_000), "12.2T");
        assert_eq!(count(u64::MAX), "18.4E");
    }

    #[test]
    fn promotes_before_rounding_to_a_thousand() {
        assert_eq!(count(999_499), "999K");
        assert_eq!(count(999_500), "1M");
    }

    #[test]
    fn formats_rates_compactly() {
        assert_eq!(rate(0.0), "0");
        assert_eq!(rate(f64::NAN), "0");
        assert_eq!(rate(5.42), "5.4");
        assert_eq!(rate(166_268_968_421.0), "166B");
        assert_eq!(rate(999.6), "1K");
    }
}
