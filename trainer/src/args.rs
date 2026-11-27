//! Minimal `--flag value` parser (keeps the dependency list short).

use std::collections::HashMap;

pub struct Args {
    vals: HashMap<String, Vec<String>>,
    flags: Vec<String>,
}

impl Args {
    /// `bool_flags` take no value. Every other `--name` collects the following non-flag words.
    pub fn parse(bool_flags: &[&str]) -> Result<Args, String> {
        Self::parse_from(std::env::args().skip(1), bool_flags)
    }

    pub fn parse_from(it: impl IntoIterator<Item = String>, bool_flags: &[&str]) -> Result<Args, String> {
        let mut vals: HashMap<String, Vec<String>> = HashMap::new();
        let mut flags = Vec::new();
        let mut cur: Option<String> = None;
        for a in it {
            if let Some(name) = a.strip_prefix("--") {
                if bool_flags.contains(&name) {
                    flags.push(name.to_string());
                    cur = None;
                } else {
                    vals.entry(name.to_string()).or_default();
                    cur = Some(name.to_string());
                }
            } else if let Some(c) = &cur {
                vals.get_mut(c).unwrap().push(a);
            } else {
                return Err(format!("unexpected argument '{a}'"));
            }
        }
        Ok(Args { vals, flags })
    }

    pub fn flag(&self, name: &str) -> bool {
        self.flags.iter().any(|f| f == name)
    }

    pub fn list(&self, name: &str) -> Vec<String> {
        self.vals.get(name).cloned().unwrap_or_default()
    }

    pub fn str(&self, name: &str) -> Option<String> {
        self.vals.get(name).and_then(|v| v.first().cloned())
    }

    pub fn get<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T, String> {
        match self.str(name) {
            None => Ok(default),
            Some(s) => s.parse().map_err(|_| format!("--{name}: cannot parse '{s}'")),
        }
    }

    pub fn require(&self, name: &str) -> Result<String, String> {
        self.str(name).ok_or_else(|| format!("missing --{name}"))
    }

    /// Errors on any flag not in `known`.
    pub fn check_known(&self, known: &[&str]) -> Result<(), String> {
        for k in self.vals.keys().chain(self.flags.iter()) {
            if !known.contains(&k.as_str()) {
                return Err(format!("unknown flag --{k}"));
            }
        }
        Ok(())
    }
}
